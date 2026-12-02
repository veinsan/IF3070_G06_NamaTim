"""Log-loss contour and (theta_0, theta_1) trajectory video for LogisticRegressionScratch (bonus L-04).

Visual style follows docs/DESIGN.md (flat figures, #2563EB scratch accent, #64748B reference,
#FFFFFF background, #1E293B text, DejaVu Sans, 12x5 in wide layout, 150 dpi) paired with
quiet-chrome chart craft: muted contour lines, single blue trajectory focus, tabular monospace
readout, and a synchronized loss curve on the right panel.
"""
from pathlib import Path
import shutil

import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

SCRATCH = "#2563EB"
SKLEARN = "#F97316"
REFERENCE = "#64748B"
GRID_LINE = "#E2E8F0"
CONTOUR_LINE = "#94A3B8"
BG = "#FFFFFF"
TEXT = "#1E293B"


def _resolve_ffmpeg():
    """Find ffmpeg on PATH or via imageio-ffmpeg if installed."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def _select_frame_indices(n_steps, max_frames):
    """Pick up to max_frames step indices, denser early where parameters move fastest."""
    if n_steps <= max_frames:
        return np.arange(n_steps, dtype=int)
    # blend logarithmic spacing (early movement) and linear spacing (late convergence)
    n_log = max_frames // 2
    n_lin = max_frames - n_log
    idx_log = np.round(np.geomspace(1, n_steps, n_log)).astype(int) - 1
    idx_lin = np.round(np.linspace(0, n_steps - 1, n_lin)).astype(int)
    idx = np.unique(np.concatenate(([0], idx_log, idx_lin, [n_steps - 1])))
    return idx


def _extract_trajectory_and_surface(model, X, y, feature_idx=None, grid_size=120):
    """Compute the 2D (theta_0, theta_1) trajectory and exact penalized log-loss surface."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    _, yi = np.unique(y, return_inverse=True)
    y_bin = yi.astype(float)
    n, d = X.shape

    if getattr(model, "param_history_", None) is None:
        raise ValueError(
            "model.param_history_ is missing. Fit LogisticRegressionScratch with record_params=True "
            "(or on 1-2 features) before calling make_loss_video()."
        )
    trace = np.asarray(model.param_history_, dtype=float)
    if trace.ndim != 2 or trace.shape[1] != d + 1:
        raise ValueError(f"param_history_ shape {trace.shape} does not match X with {d} features")

    if feature_idx is None:
        feature_idx = 0 if d == 1 else int(np.argmax(np.abs(model.coef_)))
    if not (0 <= feature_idx < d):
        raise ValueError(f"feature_idx {feature_idx} out of range for {d} features")

    theta0_path = trace[:, 0]
    theta1_path = trace[:, 1 + feature_idx]

    # fixed contribution of all other features (zero when d == 1)
    if d == 1:
        z_other = np.zeros(n, dtype=float)
        other_reg = 0.0
    else:
        w_other = model.coef_.copy()
        w_other[feature_idx] = 0.0
        z_other = X @ w_other
        l1_all, l2_all = model._l1_l2()
        other_reg = 0.5 * float(np.sum(l2_all * w_other * w_other)) + float(np.sum(l1_all * np.abs(w_other)))

    l1_all, l2_all = model._l1_l2()
    l1_j = float(l1_all[feature_idx]) if np.ndim(l1_all) else float(l1_all)
    l2_j = float(l2_all[feature_idx]) if np.ndim(l2_all) else float(l2_all)
    xj = X[:, feature_idx]

    # build padded grid around the trajectory
    t0_min, t0_max = float(theta0_path.min()), float(theta0_path.max())
    t1_min, t1_max = float(theta1_path.min()), float(theta1_path.max())
    span0 = max(t0_max - t0_min, 1.0)
    span1 = max(t1_max - t1_min, 1.0)
    t0_grid = np.linspace(t0_min - 0.35 * span0, t0_max + 0.35 * span0, grid_size)
    t1_grid = np.linspace(t1_min - 0.35 * span1, t1_max + 0.35 * span1, grid_size)
    T0, T1 = np.meshgrid(t0_grid, t1_grid)

    # evaluate penalized log-loss on the 2D grid in chunks to keep memory modest
    Z = np.empty_like(T0, dtype=float)
    for r in range(grid_size):
        # shape (grid_size, n)
        logits = T0[r, :, None] + T1[r, :, None] * xj[None, :] + z_other[None, :]
        data_loss = np.mean(np.logaddexp(0.0, logits) - y_bin[None, :] * logits, axis=1)
        Z[r, :] = data_loss + 0.5 * l2_j * (T1[r, :] ** 2) + l1_j * np.abs(T1[r, :]) + other_reg

    # exact loss along the full parameter history (matches model.history_)
    if len(getattr(model, "history_", [])) == len(trace) - 1:
        w0, b0 = trace[0, 1:], trace[0, 0]
        loss0 = model._objective(X, y_bin, w0, b0, l1_all, l2_all)
        loss_path = np.concatenate(([loss0], np.asarray(model.history_, dtype=float)))
    else:
        loss_path = np.array(
            [model._objective(X, y_bin, row[1:], row[0], l1_all, l2_all) for row in trace],
            dtype=float,
        )

    return theta0_path, theta1_path, loss_path, T0, T1, Z, feature_idx


def make_loss_video(
    model,
    X,
    y,
    path,
    feature_idx=None,
    feature_name=None,
    fps=20,
    max_frames=100,
    dpi=150,
    title=None,
):
    """Render an animation of the log-loss contour and (theta_0, theta_1) training trajectory.

    Saves to `path` (.mp4 via ffmpeg, or .gif via Pillow). Returns a summary dict with the output
    path, frame count, and start/end objective values.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    theta0, theta1, losses, T0, T1, Z, fidx = _extract_trajectory_and_surface(model, X, y, feature_idx=feature_idx)
    frames = _select_frame_indices(len(theta0), max_frames)
    # hold the final converged frame briefly (~0.6s) so viewers can inspect the minimum
    hold = max(1, int(round(fps * 0.6)))
    frame_seq = np.concatenate([frames, np.full(hold, frames[-1], dtype=int)])

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax_c, ax_l) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        dpi=dpi,
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28},
        facecolor=BG,
    )
    for ax in (ax_c, ax_l):
        ax.set_facecolor(BG)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(CONTOUR_LINE)
        ax.spines["bottom"].set_color(CONTOUR_LINE)
        ax.tick_params(colors=TEXT, labelsize=9)

    # contour levels concentrated near the minimum for clear visual depth without loud color noise
    z_min, z_max = float(Z.min()), float(Z.max())
    span_z = max(z_max - z_min, 1e-6)
    levels = z_min + span_z * np.geomspace(0.005, 1.0, 18)
    levels = np.unique(levels)

    ax_c.contourf(T0, T1, Z, levels=levels, cmap="Blues", alpha=0.22)
    cs = ax_c.contour(T0, T1, Z, levels=levels, colors=CONTOUR_LINE, linewidths=0.75, alpha=0.85)
    ax_c.clabel(cs, levels=levels[::3], inline=True, fontsize=7.5, fmt="%.2f", colors=REFERENCE)

    # mark start and final converged position quietly
    ax_c.scatter(
        [theta0[0]],
        [theta1[0]],
        s=44,
        facecolors=BG,
        edgecolors=REFERENCE,
        linewidths=1.5,
        zorder=4,
        label="Start",
    )
    ax_c.scatter(
        [theta0[-1]],
        [theta1[-1]],
        s=70,
        marker="x",
        color=TEXT,
        linewidths=1.5,
        zorder=4,
        label="Final",
    )

    (traj_line,) = ax_c.plot([], [], color=SCRATCH, linewidth=2.0, zorder=5, label="Trajectory")
    (curr_dot,) = ax_c.plot(
        [],
        [],
        marker="o",
        markersize=7,
        color=SCRATCH,
        markeredgecolor=BG,
        markeredgewidth=1.2,
        zorder=6,
    )

    fname = feature_name or f"x{fidx}"
    ax_c.set_xlabel(r"$\theta_0$ (bias)", fontsize=11, color=TEXT, labelpad=6)
    ax_c.set_ylabel(rf"$\theta_1$ ({fname})", fontsize=11, color=TEXT, labelpad=6)
    ax_c.set_title("Log-loss contour and parameter trajectory", fontsize=12, fontweight="bold", color=TEXT, pad=10)
    ax_c.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID_LINE, fontsize=8.5)

    # right panel: synchronized loss curve
    steps = np.arange(len(losses))
    ax_l.plot(steps, losses, color=GRID_LINE, linewidth=1.2, zorder=1)
    ax_l.axhline(losses[-1], color=REFERENCE, linestyle="--", linewidth=1.0, zorder=2, label=f"Final {losses[-1]:.4f}")
    (loss_line,) = ax_l.plot([], [], color=SCRATCH, linewidth=2.0, zorder=3, label="Log-loss")
    (loss_dot,) = ax_l.plot(
        [],
        [],
        marker="o",
        markersize=6,
        color=SCRATCH,
        markeredgecolor=BG,
        markeredgewidth=1.2,
        zorder=4,
    )

    y_pad = max(0.06 * (losses.max() - losses.min()), 0.02)
    ax_l.set_xlim(0, max(1, len(losses) - 1))
    ax_l.set_ylim(max(0.0, losses.min() - y_pad), losses.max() + y_pad)
    ax_l.grid(axis="y", color=GRID_LINE, linewidth=0.7)
    ax_l.set_xlabel("Iteration", fontsize=11, color=TEXT, labelpad=6)
    ax_l.set_ylabel("Penalized log-loss", fontsize=11, color=TEXT, labelpad=6)
    ax_l.set_title("Training objective", fontsize=12, fontweight="bold", color=TEXT, pad=10)
    ax_l.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID_LINE, fontsize=8.5)

    main_title = title or f"Logistic Regression ({model.optimizer.upper()}) convergence"
    fig.suptitle(main_title, fontsize=14, fontweight="bold", color=TEXT, y=0.97)
    readout = fig.text(
        0.5,
        0.905,
        "",
        ha="center",
        va="center",
        fontsize=9.5,
        family="monospace",
        color=REFERENCE,
    )
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.14, top=0.80)

    total_steps = len(theta0) - 1

    def _update(step_idx):
        traj_line.set_data(theta0[: step_idx + 1], theta1[: step_idx + 1])
        curr_dot.set_data([theta0[step_idx]], [theta1[step_idx]])
        loss_line.set_data(steps[: step_idx + 1], losses[: step_idx + 1])
        loss_dot.set_data([steps[step_idx]], [losses[step_idx]])
        readout.set_text(
            f"step {step_idx:04d}/{total_steps:04d}   "
            f"theta_0 = {theta0[step_idx]:+7.3f}   "
            f"theta_1 = {theta1[step_idx]:+7.3f}   "
            f"loss = {losses[step_idx]:.4f}"
        )
        return traj_line, curr_dot, loss_line, loss_dot, readout

    anim = animation.FuncAnimation(fig, _update, frames=frame_seq, interval=1000 / fps, blit=False)

    suffix = out_path.suffix.lower()
    if suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        ffmpeg_exe = _resolve_ffmpeg()
        if not ffmpeg_exe:
            plt.close(fig)
            raise RuntimeError(
                "ffmpeg executable not found for MP4 export. Install ffmpeg or `pip install imageio-ffmpeg`, "
                "or pass a .gif path."
            )
        matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg_exe
        writer = animation.FFMpegWriter(
            fps=fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p"],
        )

    anim.save(str(out_path), writer=writer, dpi=dpi)
    plt.close(fig)
    return {
        "path": str(out_path),
        "frames": int(len(frame_seq)),
        "start_loss": float(losses[0]),
        "end_loss": float(losses[-1]),
        "theta0_final": float(theta0[-1]),
        "theta1_final": float(theta1[-1]),
    }
