from __future__ import annotations
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from numba import njit
from .domain import PITCH_LENGTH_M, PITCH_WIDTH_M

TRACKING_DTYPE = np.dtype([
    ("frame_id", np.int64),
    ("timestamp_ms", np.int64),
    ("player_id", np.int32),
    ("x", np.float32),
    ("y", np.float32),
    ("speed", np.float32),
    ("accel", np.float32),
    ("is_home", np.bool_),
])


def write_tracking_hdf5(
    filepath: str,
    structured_arr: np.ndarray,
    dataset_name: str = "tracking_25hz",
) -> None:
    with h5py.File(filepath, "w") as f:
        f.create_dataset(
            dataset_name,
            data=structured_arr,
            chunks=True,
            compression="gzip",
            compression_opts=4,
        )


def read_tracking_hdf5(
    filepath: str,
    dataset_name: str = "tracking_25hz",
) -> np.ndarray:
    with h5py.File(filepath, "r") as f:
        return f[dataset_name][:]


@njit
def solve_xt_markov(
    shoot_prob: np.ndarray,
    goal_prob: np.ndarray,
    move_prob: np.ndarray,
    trans_probs: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    m, k = shoot_prob.shape
    xt = np.zeros((m, k), dtype=np.float64)
    immediate_reward = shoot_prob * goal_prob

    for _ in range(max_iter):
        next_xt = np.zeros((m, k), dtype=np.float64)
        max_diff = 0.0

        for i in range(m):
            for j in range(k):
                continuation = 0.0
                for u in range(m):
                    for v in range(k):
                        continuation += trans_probs[i, j, u, v] * xt[u, v]
                val = immediate_reward[i, j] + move_prob[i, j] * continuation
                next_xt[i, j] = val
                diff = abs(val - xt[i, j])
                if diff > max_diff:
                    max_diff = diff

        xt = next_xt
        if max_diff < tol:
            break

    return xt


def render_dashboard(xt_grid: np.ndarray, pass_edges: np.ndarray, out_png: str) -> None:
    fig, (ax_hm, ax_ps) = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(xt_grid.T, cmap="YlGnBu", ax=ax_hm, cbar_kws={"label": "xT"})
    ax_hm.set_title("Expected Threat (xT) Grid")
    ax_hm.set_xlabel("X Zone")
    ax_hm.set_ylabel("Y Zone")

    ax_ps.set_xlim(0, PITCH_LENGTH_M)
    ax_ps.set_ylim(0, PITCH_WIDTH_M)
    ax_ps.set_title("Pass Network")
    ax_ps.set_xlabel("x (m)")
    ax_ps.set_ylabel("y (m)")

    max_cnt = max(float(pass_edges[:, 4].max()), 1.0) if len(pass_edges) else 1.0
    for x0, y0, x1, y1, cnt in pass_edges:
        lw = 0.5 + 4.0 * (cnt / max_cnt)
        ax_ps.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", lw=lw, alpha=0.8, color="#1f4e78"),
        )

    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close(fig)
