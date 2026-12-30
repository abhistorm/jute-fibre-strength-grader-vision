"""Jute fibre strength/quality grader: synthetic renderer, from-scratch
segmentation and features, NumPy MLP grader, honest baselines."""
from .renderer import GRADE_NAMES, BundleSample, render_bundle, render_tray
from .segmentation import segment_defects, segment_fibre
from .features import FEATURE_NAMES, extract_features, feature_vector
from .model import MLPGrader

__all__ = ["GRADE_NAMES", "BundleSample", "render_bundle", "render_tray",
           "segment_fibre", "segment_defects", "FEATURE_NAMES",
           "extract_features", "feature_vector", "MLPGrader"]
__version__ = "1.0.0"
