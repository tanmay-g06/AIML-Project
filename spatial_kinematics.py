from __future__ import annotations
from typing import Tuple
import numpy as np
from numba import float64, guvectorize, int64
from numpy.lib.stride_tricks import sliding_window_view
from .domain import DEFAULT_FPS, PITCH_LENGTH_M, PITCH_WIDTH_M


def compute_kinematics_strided(
    pos_xy: np.ndarray, fps: float = DEFAULT_FPS
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dt = 1.0 / fps
    win = sliding_window_view(pos_xy, window_shape=3, axis=0)
    p_prev, p_curr, p_next = win[..., 0], win[..., 1], win[..., 2]

    vel_xy = (p_next - p_prev) / (2.0 * dt)
    acc_xy = (p_next - 2.0 * p_curr + p_prev) / (dt ** 2)

    speed = np.hypot(vel_xy[..., 0], vel_xy[..., 1])
    accel = np.hypot(acc_xy[..., 0], acc_xy[..., 1])
    return speed, accel, vel_xy


@guvectorize(
    [(float64[:, :], float64[:, :], int64[:])],
    "(p,d),(n,d)->(p)",
    nopython=True,
    target="cpu",
)
def voronoi_nearest_player(grid_pts: np.ndarray, player_pts: np.ndarray, nearest_idx: np.ndarray) -> None:
    num_grid = grid_pts.shape[0]
    num_players = player_pts.shape[0]
    for i in range(num_grid):
        gx, gy = grid_pts[i, 0], grid_pts[i, 1]
        best_j = 0
        best_d2 = 1e300
        for j in range(num_players):
            dx = gx - player_pts[j, 0]
            dy = gy - player_pts[j, 1]
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        nearest_idx[i] = best_j


def build_pitch_grid(
    length: float = PITCH_LENGTH_M,
    width: float = PITCH_WIDTH_M,
    nx: int = 35,
    ny: int = 22,
) -> np.ndarray:
    xs = np.linspace(0.0, length, nx)
    ys = np.linspace(0.0, width, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()])
