"""Video prediction metrics following the SRVP protocol (Franceschi et al., 2020).

- ``metrics.ssim``  : SSIM from https://github.com/edouardelasalles/srvp (PyTorch PR #22289).
- ``metrics.fvd`` / ``metrics.score`` : TF2-eager port of SRVP's FVD (TF-Hub I3D, Kinetics-400).
  The original TF1 code (tf.Session / tf.contrib / hub.Module) does not run on TF 2.x;
  only the API calls were ported, the preprocessing and Frechet distance are unchanged.

Public surface: ``from metrics.score import fvd`` and ``from metrics.ssim import ssim_loss``.
"""
