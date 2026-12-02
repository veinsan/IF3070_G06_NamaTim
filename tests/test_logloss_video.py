import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

from src.models.logistic_regression import LogisticRegressionScratch
from src.viz.logloss_video import _resolve_ffmpeg, make_loss_video


def _toy_1d():
    X, y = make_classification(
        n_samples=200,
        n_features=1,
        n_informative=1,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=1.4,
        random_state=42,
    )
    X = StandardScaler().fit_transform(X)
    return X, y


def test_make_loss_video_gif_and_trajectory_converges(tmp_path):
    X, y = _toy_1d()
    m = LogisticRegressionScratch(penalty="l2", alpha=1e-3, optimizer="gd", n_iter=80, tol=0.0).fit(
        X, y, init_params=[-1.8, -1.5]
    )
    out = tmp_path / "contour.gif"
    info = make_loss_video(m, X, y, out, feature_name="x_demo", fps=10, max_frames=20, dpi=80)
    assert out.exists() and out.stat().st_size > 0
    assert info["end_loss"] < info["start_loss"]
    assert info["frames"] > 5


def test_make_loss_video_mp4_when_ffmpeg_available(tmp_path):
    if _resolve_ffmpeg() is None:
        pytest.skip("ffmpeg not installed in this environment")
    X, y = _toy_1d()
    m = LogisticRegressionScratch(penalty="l2", alpha=1e-3, optimizer="adam", n_iter=80, tol=0.0).fit(
        X, y, init_params=[-1.8, -1.5]
    )
    out = tmp_path / "contour.mp4"
    info = make_loss_video(m, X, y, out, feature_name="x_demo", fps=10, max_frames=20, dpi=80)
    assert out.exists() and out.stat().st_size > 0
    assert info["end_loss"] < info["start_loss"]


def test_make_loss_video_requires_param_history(tmp_path):
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    m = LogisticRegressionScratch(optimizer="gd", n_iter=20, record_params=False).fit(X, y)
    assert m.param_history_ is None
    with pytest.raises(ValueError, match="param_history_"):
        make_loss_video(m, X, y, tmp_path / "fail.gif")
