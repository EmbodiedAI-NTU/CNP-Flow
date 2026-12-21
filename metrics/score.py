# Copyright 2020 Mickael Chen, Edouard Delasalles, Jean-Yves Franceschi, Patrick Gallinari, Sylvain Lamprier
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified in 2026 by EAILab (CNP-Flow): ported from TensorFlow 1 to TensorFlow 2 eager mode.

"""TF2-eager port of SRVP's metrics/fvd/score.py:fvd(real, fake)."""

from __future__ import annotations

import math

import numpy as np
import tensorflow as tf
import torch

from .fvd import calculate_fvd_np, create_id3_embedding, preprocess_uint8


def compute_embedding(x_thwc_scaled255: torch.Tensor) -> np.ndarray:
    """Run a chunk of 16 videos through I3D and return [16, D] features.

    Args:
      x_thwc_scaled255: torch.Tensor [16, T, H, W, 3] in 0..255 (float).
    """
    x_np = x_thwc_scaled255.detach().cpu().numpy().astype(np.float32)
    x_tf = tf.constant(x_np)
    proc = preprocess_uint8(x_tf, target_resolution=(224, 224))
    emb = create_id3_embedding(proc)
    return emb.numpy()


def fvd(real: torch.Tensor, fake: torch.Tensor) -> float:
    """Compute FVD on a paired batch of real vs fake videos.

    Args:
      real, fake: torch.Tensor [T, B, C, H, W] in [0, 1] (CPU). Must have B>=16.
    Returns:
      float — the Frechet Video Distance.
    """
    n_ex = real.shape[1]
    assert n_ex >= 16, f"FVD requires at least 16 samples, got {n_ex}"

    if real.shape[2] == 1:
        real = real.repeat(1, 1, 3, 1, 1)
        fake = fake.repeat(1, 1, 3, 1, 1)

    real = real.permute(1, 0, 3, 4, 2).contiguous() * 255.0  # [B, T, H, W, 3]
    fake = fake.permute(1, 0, 3, 4, 2).contiguous() * 255.0

    embeddings_real = []
    embeddings_fake = []
    for k in range(int(math.ceil(n_ex / 16))):
        start = k * 16
        stop = min(n_ex, (k + 1) * 16)
        n_k = stop - start
        real_k = real[start:stop]
        fake_k = fake[start:stop]
        if n_k < 16:
            # SRVP pads the last short chunk by re-using the start of the data
            # so I3D always sees a full batch of 16 (the saved model is locked).
            real_k = torch.cat([real_k, real[: 16 - n_k]], 0)
            fake_k = torch.cat([fake_k, fake[: 16 - n_k]], 0)
        emb_real_k = compute_embedding(real_k)
        emb_fake_k = compute_embedding(fake_k)
        if n_k < 16:
            emb_real_k = emb_real_k[:n_k]
            emb_fake_k = emb_fake_k[:n_k]
        embeddings_real.append(emb_real_k)
        embeddings_fake.append(emb_fake_k)

    embeddings_real_np = np.concatenate(embeddings_real, axis=0)
    embeddings_fake_np = np.concatenate(embeddings_fake, axis=0)
    return calculate_fvd_np(embeddings_real_np, embeddings_fake_np)


def _extract_embeddings(videos_bthwc_255: torch.Tensor) -> np.ndarray:
    """Extract I3D embeddings for an arbitrary number of videos."""
    n = videos_bthwc_255.shape[0]
    embeddings = []
    for k in range(int(math.ceil(n / 16))):
        start = k * 16
        stop = min(n, (k + 1) * 16)
        n_k = stop - start
        chunk = videos_bthwc_255[start:stop]
        if n_k < 16:
            chunk = torch.cat([chunk, videos_bthwc_255[:16 - n_k]], 0)
        emb = compute_embedding(chunk)
        if n_k < 16:
            emb = emb[:n_k]
        embeddings.append(emb)
    return np.concatenate(embeddings, axis=0)


def fvd_asymmetric(real: torch.Tensor, fake: torch.Tensor) -> float:
    """FVD with different numbers of real and fake videos.

    Args:
      real: [T, B_real, C, H, W] in [0, 1]
      fake: [T, B_fake, C, H, W] in [0, 1]
    """
    n_real = real.shape[1]
    n_fake = fake.shape[1]
    assert n_real >= 16 and n_fake >= 16

    if real.shape[2] == 1:
        real = real.repeat(1, 1, 3, 1, 1)
        fake = fake.repeat(1, 1, 3, 1, 1)

    real_bthwc = real.permute(1, 0, 3, 4, 2).contiguous() * 255.0
    fake_bthwc = fake.permute(1, 0, 3, 4, 2).contiguous() * 255.0

    print(f"  Extracting I3D: {n_real} real...", flush=True)
    emb_real = _extract_embeddings(real_bthwc)
    print(f"  Extracting I3D: {n_fake} fake...", flush=True)
    emb_fake = _extract_embeddings(fake_bthwc)

    return calculate_fvd_np(emb_real, emb_fake)
