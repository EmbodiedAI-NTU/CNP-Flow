from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from torchdiffeq import odeint
from tqdm import tqdm

from lutils.configuration import Configuration
from lutils.dict_wrapper import DictWrapper
from model.vector_field_regressor import build_vector_field_regressor
from model.vqgan.taming.autoencoder import vq_f8_ddconfig, vq_f8_small_ddconfig, vq_f16_ddconfig, VQModelInterface
from model.vqgan.vqvae import build_vqvae


class Model(nn.Module):
    def __init__(self, config: Configuration):
        super(Model, self).__init__()

        self.config = config
        self.sigma = config["sigma"]

        if config["autoencoder"]["type"] == "ours":
            self.ae = build_vqvae(
                config=config["autoencoder"],
                convert_to_sequence=True)
            self.ae.backbone.load_from_ckpt(config["autoencoder"]["ckpt_path"])
        else:
            if config["autoencoder"]["config"] == "f8":
                ae_config = vq_f8_ddconfig
            elif config["autoencoder"]["config"] == "f8_small":
                ae_config = vq_f8_small_ddconfig
            else:
                ae_config = vq_f16_ddconfig
            self.ae = VQModelInterface(ae_config, config["autoencoder"]["ckpt_path"])

        self.vector_field_regressor = build_vector_field_regressor(
            config=self.config["vector_field_regressor"])

    def load_from_ckpt(self, ckpt_path: str):
        loaded_state = torch.load(ckpt_path, map_location="cpu")

        is_ddp = False
        for k in loaded_state["model"]:
            if k.startswith("module"):
                is_ddp = True
                break
        if is_ddp:
            state = {k.replace("module.", ""): v for k, v in loaded_state["model"].items()}
        else:
            state = {f"module.{k}": v for k, v in loaded_state["model"].items()}

        dmodel = self.module if isinstance(self, torch.nn.parallel.DistributedDataParallel) else self
        dmodel.load_state_dict(state)

    def forward(
            self,
            observations: torch.Tensor) -> DictWrapper[str, Any]:
        """

        :param observations: [b, num_observations, num_channels, height, width]
        """

        batch_size = observations.size(0)
        num_observations = observations.size(1)
        assert num_observations > 2

        planning = self.config.get("planning", False)

        if planning:
            # Visual planning: target has at least 1 frame before and after it.
            # "reference" slot carries the future boundary frame; "conditioning" slot carries the past frame.
            assert num_observations > 2, "Need at least 3 frames for planning mode"
            target_frames_indices = torch.randint(low=1, high=num_observations - 1, size=[batch_size])
            target_frames = observations[torch.arange(batch_size), target_frames_indices]
            # Past conditioning frame: sampled from [0, target)
            conditioning_frames_indices = torch.cat(
                [torch.randint(low=0, high=int(s), size=[1]) for s in target_frames_indices], dim=0)
            conditioning_frames = observations[torch.arange(batch_size), conditioning_frames_indices]
            # Future conditioning frame: sampled from (target, num_observations)
            reference_frames_indices = torch.cat(
                [torch.randint(low=int(s) + 1, high=num_observations, size=[1]) for s in target_frames_indices], dim=0)
            reference_frames = observations[torch.arange(batch_size), reference_frames_indices]
            # Distance: total span between the two conditioning frames
            index_distances = (reference_frames_indices - conditioning_frames_indices).float().to(observations.device)
        else:
            # Original video prediction: reference = frame just before target
            target_frames_indices = torch.randint(low=2, high=num_observations, size=[batch_size])
            target_frames = observations[torch.arange(batch_size), target_frames_indices]
            reference_frames_indices = target_frames_indices - 1
            reference_frames = observations[torch.arange(batch_size), reference_frames_indices]
            # Fixed training condition: always use t-2 as condition when target is t.
            conditioning_frames_indices = target_frames_indices - 2
            conditioning_frames = observations[torch.arange(batch_size), conditioning_frames_indices]
            index_distances = torch.ones(batch_size, device=observations.device, dtype=torch.float32)

        # Encode observations to latent codes
        with torch.no_grad():
            self.ae.eval()
            input_frames = torch.stack([target_frames, reference_frames, conditioning_frames], dim=1)
            if self.config["autoencoder"]["type"] == "ours":
                latents = self.ae(input_frames).latents
            else:
                flat_input_frames = rearrange(input_frames, "b n c h w -> (b n) c h w")
                flat_latents = self.ae.encode(flat_input_frames)
                latents = rearrange(flat_latents, "(b n) c h w -> b n c h w", n=3)
        target_latents = latents[:, 0]
        reference_latents = latents[:, 1]
        conditioning_latents = latents[:, 2]

        # Sample input latents
        noise = torch.randn_like(target_latents).to(target_latents.dtype).to(target_latents.device)
        timestamps = torch.rand(batch_size, 1, 1, 1).to(target_latents.dtype).to(target_latents.device)
        input_latents = (1 - (1 - self.sigma) * timestamps) * noise + timestamps * target_latents

        # Calculate target vectors
        target_vectors = (target_latents - (1 - self.sigma) * input_latents) / (1 - (1 - self.sigma) * timestamps)

        # Predict vectors
        reconstructed_vectors = self.vector_field_regressor(
            input_latents=input_latents,
            reference_latents=reference_latents,
            conditioning_latents=conditioning_latents,
            index_distances=index_distances,
            timestamps=timestamps.squeeze(3).squeeze(2).squeeze(1))

        return DictWrapper(
            # Inputs
            observations=observations,

            # Data for loss calculation
            reconstructed_vectors=reconstructed_vectors,
            target_vectors=target_vectors)

    @torch.no_grad()
    def generate_frames(
            self,
            observations: torch.Tensor,
            num_frames: int = None,
            steps: int = 100,
            warm_start: float = 0.0,
            past_horizon: int = -1,
            conditioning_mode: str = "tminus2",
            verbose: bool = False) -> torch.Tensor:
        """
        Generates num_frames frames conditioned on observations

        :param observations: [b, num_observations, num_channels, height, width]
        :param num_frames: number of frames to generate
        :param warm_start: part of the integration path to jump to
        :param steps: number of steps for sampling
        :param past_horizon: number of frames to condition on
        :param conditioning_mode: 'tminus2' (fixed t-2) or 'random' (uniform random history)
        :param verbose: whether to display loading bar
        """
        if conditioning_mode not in {"tminus2", "random"}:
            raise ValueError(
                f"Unknown conditioning_mode='{conditioning_mode}'. "
                "Expected one of {'tminus2', 'random'}."
            )

        # Encode observations to latents
        self.ae.eval()
        if self.config["autoencoder"]["type"] == "ours":
            latents = self.ae(observations).latents
        else:
            flat_input_frames = rearrange(observations, "b n c h w -> (b n) c h w")
            flat_latents = self.ae.encode(flat_input_frames)
            latents = rearrange(flat_latents, "(b n) c h w -> b n c h w", n=observations.size(1))

        b, n, c, h, w = latents.shape
        if n == 1:
            latents = latents[:, [0, 0]]

        # Generate future latents
        gen = tqdm(range(num_frames), desc="Generating frames", disable=not verbose, leave=False)
        for _ in gen:
            def f(t: torch.Tensor, y: torch.Tensor):
                higher_bound = latents.size(1) - 1  # last latent = t-1

                if conditioning_mode == "tminus2":
                    cond_idx = max(0, higher_bound - 1)
                    conditioning_latents_indices = torch.full(
                        (b,), fill_value=cond_idx, dtype=torch.long, device=latents.device
                    )
                else:
                    lower_bound = 0 if past_horizon == -1 else max(0, latents.size(1) - past_horizon)
                    if lower_bound >= higher_bound:
                        lower_bound = max(0, higher_bound - 1)
                    conditioning_latents_indices = torch.randint(
                        low=lower_bound, high=higher_bound, size=(b,), device=latents.device
                    )

                conditioning_latents = latents[torch.arange(b, device=latents.device), conditioning_latents_indices]
                reference_latents = latents[:, higher_bound]
                index_distances = (higher_bound - conditioning_latents_indices).to(y.device, dtype=y.dtype)

                return self.vector_field_regressor(
                    input_latents=y,
                    reference_latents=reference_latents,
                    conditioning_latents=conditioning_latents,
                    index_distances=index_distances,
                    timestamps=t * torch.ones(b, device=latents.device, dtype=y.dtype),
                )


            # Initialize with noise
            noise = torch.randn([b, c, h, w]).to(latents.device)
            y0 = (1 - (1 - self.sigma) * warm_start) * noise + warm_start * latents[:, -1]

            # Solve ODE
            integration_points = max(1, int((1 - warm_start) * steps))
            next_latents = odeint(
                f,
                y0,
                t=torch.linspace(warm_start, 1, integration_points).to(y0.device),
                method="rk4"
            )[-1]
            latents = torch.cat([latents, next_latents.unsqueeze(1)], dim=1)

        # Close loading bar
        gen.close()

        if n == 1:
            latents = latents[:, 1:]

        # Decode to image space
        latents = rearrange(latents, "b n c h w -> (b n) c h w")
        if self.config["autoencoder"]["type"] == "ours":
            reconstructed_observations = self.ae.backbone.decode_from_latents(latents)
        else:
            reconstructed_observations = self.ae.decode(latents)
        reconstructed_observations = rearrange(reconstructed_observations, "(b n) c h w -> b n c h w", b=b)

        return reconstructed_observations

    @torch.no_grad()
    def generate_interpolation(
            self,
            source: torch.Tensor,
            target: torch.Tensor,
            num_frames: int,
            steps: int = 100,
            verbose: bool = False) -> torch.Tensor:
        """
        Infills num_frames frames between source and target (visual planning).

        :param source: [b, num_channels, height, width] — first boundary frame
        :param target: [b, num_channels, height, width] — last boundary frame
        :param num_frames: number of frames to generate between source and target
        :param steps: number of ODE integration steps
        :param verbose: whether to display progress bar
        :return: [b, num_frames+2, num_channels, height, width] (source + infilled + target)
        """
        self.ae.eval()

        # Encode source and target together
        src_tgt = torch.stack([source, target], dim=1)  # [b, 2, c, h, w]
        if self.config["autoencoder"]["type"] == "ours":
            src_tgt_latents = self.ae(src_tgt).latents
        else:
            flat = rearrange(src_tgt, "b n c h w -> (b n) c h w")
            flat_lat = self.ae.encode(flat)
            src_tgt_latents = rearrange(flat_lat, "(b n) c h w -> b n c h w", n=2)

        src_latent = src_tgt_latents[:, 0]   # [b, c, h, w]
        tgt_latent = src_tgt_latents[:, 1]   # [b, c, h, w]
        b, c, h, w = src_latent.shape

        # Keep a running list of generated latents (starts with source at index 0)
        generated = [src_latent]

        gen = tqdm(range(1, num_frames + 1), desc="Interpolating frames", disable=not verbose, leave=False)
        for i in gen:
            # Distance from the previous generated frame (at index i-1) to the target (at index num_frames+1)
            dist_val = float(num_frames + 1 - (i - 1))
            past_cond = generated[-1]

            def f(t: torch.Tensor, y: torch.Tensor,
                  _past=past_cond, _dist=dist_val):
                dist = torch.full([b], _dist, dtype=y.dtype, device=y.device)
                return self.vector_field_regressor(
                    input_latents=y,
                    reference_latents=tgt_latent,    # future boundary
                    conditioning_latents=_past,       # past context
                    index_distances=dist,
                    timestamps=t * torch.ones(b, device=y.device, dtype=y.dtype))

            noise = torch.randn([b, c, h, w], device=src_latent.device, dtype=src_latent.dtype)
            next_latent = odeint(
                f, noise,
                t=torch.linspace(0, 1, steps, device=src_latent.device),
                method="rk4"
            )[-1]
            generated.append(next_latent)

        gen.close()

        # Append target and decode the full sequence
        generated.append(tgt_latent)
        latents = torch.stack(generated, dim=1)  # [b, num_frames+2, c, h, w]
        n_total = latents.size(1)

        latents = rearrange(latents, "b n c h w -> (b n) c h w")
        if self.config["autoencoder"]["type"] == "ours":
            reconstructed = self.ae.backbone.decode_from_latents(latents)
        else:
            reconstructed = self.ae.decode(latents)
        reconstructed = rearrange(reconstructed, "(b n) c h w -> b n c h w", b=b)

        return reconstructed
