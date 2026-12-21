"""I3D features (TF-Hub, Kinetics-400) and Frechet distance used for the paper's FVD numbers.

Videos are resized to 224x224 (bilinear), scaled to [-1, 1] and fed to
https://tfhub.dev/deepmind/i3d-kinetics-400/1 on the CPU. FVD is the Frechet distance
between the pooled real and generated feature sets.
"""

from __future__ import annotations

import os

import numpy as np
import scipy.linalg
import torch

_I3D_URL = "https://tfhub.dev/deepmind/i3d-kinetics-400/1"
_LAYER = None


def _get_layer():
    global _LAYER
    if _LAYER is None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        import tensorflow as tf
        import tensorflow_hub as hub

        tf.config.set_visible_devices([], "GPU")  # keep the GPU for the video model
        _LAYER = hub.KerasLayer(_I3D_URL)
    return _LAYER


@torch.no_grad()
def extract_i3d_features(videos_btchw01: torch.Tensor, batch_size: int = 16) -> np.ndarray:
    """[N, T, C, H, W] float tensor in [0, 1] -> [N, 400] float32 I3D features."""
    import tensorflow as tf

    layer = _get_layer()
    n, t, c, h, w = videos_btchw01.shape
    vids = videos_btchw01.detach().float().cpu()
    if (h, w) != (224, 224):
        vids = torch.nn.functional.interpolate(
            vids.reshape(n * t, c, h, w), size=(224, 224), mode="bilinear", align_corners=False
        ).reshape(n, t, c, 224, 224)
    vids = (vids.permute(0, 1, 3, 4, 2).numpy() * 2.0 - 1.0).astype(np.float32)  # NTHWC in [-1, 1]
    feats = [layer(tf.constant(vids[s:s + batch_size])).numpy() for s in range(0, n, batch_size)]
    return np.concatenate(feats, axis=0).astype(np.float32)


def fvd_from_features(real_feats: np.ndarray, fake_feats: np.ndarray) -> float:
    mu_r, mu_f = real_feats.astype(np.float64).mean(0), fake_feats.astype(np.float64).mean(0)
    sig_r = np.cov(real_feats.astype(np.float64), rowvar=False)
    sig_f = np.cov(fake_feats.astype(np.float64), rowvar=False)
    covmean, _ = scipy.linalg.sqrtm(sig_f @ sig_r, disp=False)
    return float(np.real(np.square(mu_f - mu_r).sum() + np.trace(sig_f + sig_r - 2.0 * covmean)))
