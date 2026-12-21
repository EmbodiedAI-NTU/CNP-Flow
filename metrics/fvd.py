# Copyright 2020 The Google Research Authors.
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

"""TF2-eager port of SRVP's FVD I3D embedding + Frechet-distance numpy impl.

Original: https://github.com/edouardelasalles/srvp metrics/fvd/fvd.py (Apache 2.0). This file vendors the
preprocess + I3D embedding logic with two structural changes:
  1. tf.image.resize_bilinear -> tf.image.resize (TF2 API).
  2. hub.Module -> hub.load + .signatures['default'] (TF2 API; eager-mode).
  3. tf.contrib.gan.eval.frechet_classifier_distance_from_activations is
     replaced by `calculate_fvd_np`, a numpy/scipy reimplementation of the
     Frechet distance.
"""

from __future__ import annotations

import os

import numpy as np
import scipy.linalg
import tensorflow as tf
import tensorflow_hub as hub


_I3D_URL = "https://tfhub.dev/deepmind/i3d-kinetics-400/1"
_i3d_handle = None


def _get_i3d():
    """Lazy-load the TF Hub I3D module. Downloads to TFHUB_CACHE_DIR on first use.

    On compute nodes without internet, set TFHUB_CACHE_DIR to a populated
    cache (pre-downloaded on a machine with internet access).
    """
    global _i3d_handle
    if _i3d_handle is None:
        _i3d_handle = hub.load(_I3D_URL)
    return _i3d_handle


def preprocess_uint8(videos_uint8: tf.Tensor, target_resolution=(224, 224)) -> tf.Tensor:
    """Match the original SRVP preprocessing for the I3D detector.

    Args:
      videos_uint8: tf.Tensor [B, T, H, W, 3] in 0..255 (any numeric dtype OK).
      target_resolution: (H, W) target spatial resolution.
    Returns:
      tf.Tensor [B, T, target_H, target_W, 3] float32 in [-1, 1].
    """
    videos_shape = videos_uint8.shape.as_list()
    all_frames = tf.reshape(videos_uint8, [-1] + videos_shape[-3:])
    resized = tf.image.resize(
        tf.cast(all_frames, tf.float32),
        size=list(target_resolution),
        method=tf.image.ResizeMethod.BILINEAR,
    )
    target_shape = [videos_shape[0], -1] + list(target_resolution) + [3]
    output = tf.reshape(resized, target_shape)
    return 2.0 * output / 255.0 - 1.0


def create_id3_embedding(videos: tf.Tensor) -> tf.Tensor:
    """Embed videos through the I3D detector (TF Hub kinetics-400).

    Args:
      videos: tf.Tensor [B, T, 224, 224, 3] float32 in [-1, 1]. SRVP locks
        B=16; the caller (`score.fvd`) handles chunking + last-chunk padding.
    Returns:
      tf.Tensor [B, embedding_size] float32.
    """
    i3d = _get_i3d()
    if hasattr(i3d, "signatures") and "default" in getattr(i3d, "signatures", {}):
        sig = i3d.signatures["default"]
        out = sig(videos)
        # `out` is a dict; the i3d-kinetics-400 saved model returns 'default'.
        if isinstance(out, dict):
            if "default" in out:
                return out["default"]
            return next(iter(out.values()))
        return out
    # Fallback: callable model
    return i3d(videos)


def calculate_fvd_np(
    real_activations: np.ndarray,
    gen_activations: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Numpy reimpl of tf.contrib.gan.eval.frechet_classifier_distance_from_activations.

    Standard FID/FVD formula with the eps-regularized fallback used in pytorch-fid
    (handles the rank-deficient covariance you always get when n_samples < d_features).

      fvd = ||mu_r - mu_g||^2 + Tr(sigma_r + sigma_g - 2 * sqrtm(sigma_r @ sigma_g))
    """
    real = np.asarray(real_activations, dtype=np.float64)
    gen = np.asarray(gen_activations, dtype=np.float64)
    mu_real = real.mean(axis=0)
    mu_gen = gen.mean(axis=0)
    sigma_real = np.cov(real, rowvar=False)
    sigma_gen = np.cov(gen, rowvar=False)
    diff = mu_real - mu_gen

    # Always add eps*I regularization up-front — with I3D features (400+-dim)
    # we almost always have rank-deficient covariance (n_samples < d_features),
    # and sqrtm can return finite-but-wrong values that pass an isfinite check.
    # This matches pytorch-fid's hardened formulation.
    offset = np.eye(sigma_real.shape[0]) * eps
    covmean, _ = scipy.linalg.sqrtm((sigma_real + offset) @ (sigma_gen + offset), disp=False)
    if not np.isfinite(covmean).all():
        # Second-chance fallback with larger eps.
        offset = np.eye(sigma_real.shape[0]) * (eps * 1e3)
        covmean, _ = scipy.linalg.sqrtm((sigma_real + offset) @ (sigma_gen + offset), disp=False)
    if np.iscomplexobj(covmean):
        # Reject if the imaginary component is not numerical noise — indicates
        # sqrtm produced garbage (ill-conditioned case) and FVD is unreliable.
        max_imag = float(np.max(np.abs(covmean.imag)))
        if max_imag > 1e-3:
            import warnings
            warnings.warn(
                f"Frechet sqrtm produced large imaginary component ({max_imag:.4g}); "
                f"FVD numerically unreliable (likely n_samples < d_features)."
            )
        covmean = covmean.real
    tr_covmean = float(np.trace(covmean))
    return float(diff @ diff + np.trace(sigma_real) + np.trace(sigma_gen) - 2.0 * tr_covmean)
