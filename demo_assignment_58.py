from __future__ import annotations
import os
import tempfile
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import seaborn as sns
import statsmodels.api as sm
import torch
import torch.nn as nn
from numba import float64, guvectorize, int64, njit
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
DEFAULT_FPS = 25.0
MAX_PLAYER_SPEED_MPS = 12.5
HIGH_SPEED_RUNNING_MPS = 5.5
TOTAL_DIST_NORM_M = 11000.0
HSR_DIST_NORM_M = 1200.0
XG_FORMULA = "is_goal ~ standardize(distance) * angle + C(body_part) + defender_pressure"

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


class PitchCoordinateError(ValueError):
    """Raised when coordinates fall outside pitch dimensions."""

    def __init__(
        self,
        x: float,
        y: float,
        pitch_length: float = PITCH_LENGTH_M,
        pitch_width: float = PITCH_WIDTH_M,
    ):
        self.x = x
        self.y = y
        super().__init__(
            f"Coordinate ({x}, {y}) outside bounds [0, {pitch_length}] x [0, {pitch_width}]."
        )


def validate_coordinates(
    x: float,
    y: float,
    length: float = PITCH_LENGTH_M,
    width: float = PITCH_WIDTH_M,
) -> None:
    if not (0.0 <= x <= length and 0.0 <= y <= width):
        raise PitchCoordinateError(x, y, length, width)


@dataclass
class Player:
    player_id: str
    name: str
    team_id: str
    jersey_number: int


@dataclass
class Team:
    team_id: str
    name: str
    is_home: bool
    players: Dict[str, Player] = field(default_factory=dict)

    def add_player(self, player: Player) -> None:
        self.players[player.player_id] = player


@dataclass
class BallEvent:
    event_id: str
    timestamp_ms: int
    match_id: str
    team_id: str
    player_id: str
    event_type: str
    x: float
    y: float
    end_x: float | None = None
    end_y: float | None = None

    def __post_init__(self) -> None:
        validate_coordinates(self.x, self.y)
        if self.end_x is not None and self.end_y is not None:
            validate_coordinates(self.end_x, self.end_y)


class Match:
    def __init__(self, match_id: str, home_team: Team, away_team: Team):
        self.match_id = match_id
        self.teams = {home_team.team_id: home_team, away_team.team_id: away_team}
        self.events: List[BallEvent] = []

    def add_event(self, event: BallEvent) -> None:
        if event.match_id != self.match_id:
            raise ValueError(f"Event {event.event_id} belongs to match {event.match_id}.")
        self.events.append(event)

    def events_to_dataframe(self) -> pd.DataFrame:
        if not self.events:
            return pd.DataFrame(columns=[
                "event_id", "timestamp_ms", "match_id", "team_id", "player_id",
                "event_type", "event_x", "event_y", "end_x", "end_y",
            ])
        return pd.DataFrame([
            {
                "event_id": e.event_id,
                "timestamp_ms": e.timestamp_ms,
                "match_id": e.match_id,
                "team_id": e.team_id,
                "player_id": e.player_id,
                "event_type": e.event_type,
                "event_x": e.x,
                "event_y": e.y,
                "end_x": e.end_x,
                "end_y": e.end_y,
            }
            for e in self.events
        ])


def synchronize_events_with_tracking(
    events_df: pd.DataFrame,
    tracking_df: pd.DataFrame,
    tolerance_ms: int = 80,
) -> pd.DataFrame:
    if tracking_df.empty:
        return events_df.copy()

    out_of_bounds = tracking_df[
        ~tracking_df["x"].between(0.0, PITCH_LENGTH_M)
        | ~tracking_df["y"].between(0.0, PITCH_WIDTH_M)
    ]
    if not out_of_bounds.empty:
        bad = out_of_bounds.iloc[0]
        raise PitchCoordinateError(float(bad["x"]), float(bad["y"]))

    # merge_asof requires the join key ('on') to be globally sorted even when grouping by 'by'.
    ev_sorted = events_df.sort_values("timestamp_ms").reset_index(drop=True)
    tr_sorted = tracking_df.sort_values("timestamp_ms").reset_index(drop=True)

    return pd.merge_asof(
        ev_sorted,
        tr_sorted,
        on="timestamp_ms",
        by="player_id",
        direction="nearest",
        tolerance=tolerance_ms,
        suffixes=("_event", "_track"),
    )


def _fit_logit_with_fallback(
    y_vec: np.ndarray,
    X_clean: pd.DataFrame,
    ridge_alpha: float,
) -> Tuple[bool, pd.Series, pd.DataFrame, pd.Series]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        try:
            fit = sm.Logit(y_vec, X_clean).fit(method="lbfgs", maxiter=1000, disp=False)
            if bool(fit.mle_retvals.get("converged", False)):
                return True, fit.params, fit.conf_int(), fit.pvalues
        except Exception:
            pass

        # L1 with L1_wt=0.0 gives ridge regularization when MLE separates or goes collinear.
        reg = sm.Logit(y_vec, X_clean).fit_regularized(
            method="l1", alpha=ridge_alpha, L1_wt=0.0, maxiter=1000, disp=False
        )
        params = pd.Series(reg.params, index=X_clean.columns)
        se = np.sqrt(np.clip(np.diag(reg.cov_params()), 1e-12, None))
        ci_df = pd.DataFrame(
            {0: params.values - 1.96 * se, 1: params.values + 1.96 * se},
            index=X_clean.columns,
        )
        pvalues = pd.Series(np.nan, index=X_clean.columns)
        return False, params, ci_df, pvalues


def fit_logit_and_calibrate_xg(shot_df: pd.DataFrame, ridge_alpha: float = 0.05) -> dict:
    # Split raw shots first so patsy standardization does not leak test-set distributions.
    train_df, test_df = train_test_split(
        shot_df, test_size=0.25, random_state=42, stratify=shot_df["is_goal"]
    )
    y_train_raw, X_train_raw = patsy.dmatrices(XG_FORMULA, data=train_df, return_type="dataframe")
    y_test_raw, X_test_raw = patsy.dmatrices(XG_FORMULA, data=test_df, return_type="dataframe")

    keep_cols = [
        col for col in X_train_raw.columns
        if col.lower() == "intercept" or X_train_raw[col].nunique() > 1
    ]
    X_train = X_train_raw[keep_cols]
    X_test = X_test_raw.reindex(columns=keep_cols, fill_value=0.0)
    y_train = np.asarray(y_train_raw).ravel()
    y_test = np.asarray(y_test_raw).ravel()

    converged, params, ci_df, pvalues = _fit_logit_with_fallback(y_train, X_train, ridge_alpha)

    # Cap extreme log-odds before exp() so non-converged estimates do not overflow to inf.
    odds_ratios = pd.DataFrame({
        "odds_ratio": np.exp(np.clip(params, -20.0, 20.0)),
        "ci_lower": np.exp(np.clip(ci_df[0], -20.0, 20.0)),
        "ci_upper": np.exp(np.clip(ci_df[1], -20.0, 20.0)),
        "p_value": pvalues,
    })

    base_clf = LogisticRegression(max_iter=1000, C=1.0 / max(ridge_alpha, 1e-4))
    calibrated_xg = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
    calibrated_xg.fit(X_train, y_train)

    xg_pred = calibrated_xg.predict_proba(X_test)[:, 1]
    return {
        "converged": converged,
        "odds_ratios": odds_ratios,
        "calibrated_model": calibrated_xg,
        "brier_score": float(brier_score_loss(y_test, xg_pred)),
        "log_loss": float(log_loss(y_test, xg_pred)),
    }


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


class SpatioTemporalFatigueNet(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 32, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.trajectory_head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )
        self.fatigue_head = nn.Sequential(
            nn.Linear(hidden_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, seq_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, h_n = self.gru(seq_x)
        last_hidden = h_n[-1]
        return self.trajectory_head(last_hidden), self.fatigue_head(last_hidden).squeeze(-1)


def compute_fatigue_from_pandas(
    df: pd.DataFrame,
    max_speed_mps: float = MAX_PLAYER_SPEED_MPS,
) -> pd.DataFrame:
    valid_mask = (
        df["x"].notna()
        & df["y"].notna()
        & df["speed"].notna()
        & df["x"].between(0.0, PITCH_LENGTH_M)
        & df["y"].between(0.0, PITCH_WIDTH_M)
        & df["speed"].between(0.0, max_speed_mps)
    )
    clean = df.loc[valid_mask].sort_values(["match_id", "player_id", "timestamp_ms"]).copy()

    dt_sec = clean.groupby(["match_id", "player_id"])["timestamp_ms"].diff().fillna(0.0) / 1000.0
    step_dist = clean["speed"] * dt_sec
    clean["step_dist_m"] = step_dist
    clean["hsr_dist_m"] = np.where(clean["speed"] >= HIGH_SPEED_RUNNING_MPS, step_dist, 0.0)

    agg = (
        clean.groupby(["match_id", "player_id"], as_index=False)
        .agg(
            total_distance_m=("step_dist_m", "sum"),
            hsr_distance_m=("hsr_dist_m", "sum"),
            peak_speed_mps=("speed", "max"),
        )
    )
    agg["fatigue_index"] = np.clip(
        (agg["total_distance_m"] / TOTAL_DIST_NORM_M) * 0.6
        + (agg["hsr_distance_m"] / HSR_DIST_NORM_M) * 0.4,
        0.0,
        1.0,
    )
    return agg


def _demo_events_and_tracking(rng: np.random.Generator) -> None:
    home = Team("T_HOME", "Nagpur United", is_home=True)
    away = Team("T_AWAY", "Deccan Rovers", is_home=False)
    for idx in range(1, 6):
        home.add_player(Player(f"H{idx}", f"HomePlayer{idx}", "T_HOME", idx))
        away.add_player(Player(f"A{idx}", f"AwayPlayer{idx}", "T_AWAY", idx))

    match = Match("M_001", home, away)
    match.add_event(BallEvent("E1", 4000, "M_001", "T_HOME", "H1", "pass", 45.0, 34.0, 62.0, 28.0))
    match.add_event(BallEvent("E2", 8000, "M_001", "T_HOME", "H2", "shot", 88.0, 34.0))

    try:
        BallEvent("E_BAD", 9000, "M_001", "T_HOME", "H1", "shot", 120.0, 34.0)
    except PitchCoordinateError as exc:
        print("[Events] Caught expected PitchCoordinateError:", exc)

    timestamps_ms = np.arange(0, 500) * 40
    rows = []
    for p_id in ["H1", "H2", "A1", "A2"]:
        xs = np.clip(rng.uniform(15.0, 95.0, size=len(timestamps_ms)), 0.0, PITCH_LENGTH_M)
        ys = np.clip(rng.uniform(10.0, 58.0, size=len(timestamps_ms)), 0.0, PITCH_WIDTH_M)
        for t_ms, x_val, y_val in zip(timestamps_ms, xs, ys):
            rows.append({"timestamp_ms": int(t_ms), "player_id": p_id, "x": float(x_val), "y": float(y_val)})

    synced = synchronize_events_with_tracking(match.events_to_dataframe(), pd.DataFrame(rows))
    print("[Events] Synchronized events shape:", synced.shape)


def _demo_xg_and_spatial(rng: np.random.Generator) -> None:
    n_shots = 200
    shots = pd.DataFrame({
        "distance": rng.uniform(5.0, 32.0, size=n_shots),
        "angle": rng.uniform(0.05, 1.2, size=n_shots),
        "body_part": rng.choice(["foot", "head", "other"], size=n_shots, p=[0.75, 0.20, 0.05]),
        "defender_pressure": rng.uniform(0.0, 1.0, size=n_shots),
    })
    latent = -1.2 - 0.08 * shots["distance"] + 1.5 * shots["angle"] - 0.9 * shots["defender_pressure"]
    shots["is_goal"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-latent)))

    xg_out = fit_logit_and_calibrate_xg(shots)
    print(f"[xG] Brier: {xg_out['brier_score']:.4f}, LogLoss: {xg_out['log_loss']:.4f}")

    pos = np.zeros((250, 10, 2), dtype=np.float64)
    pos[:, :, 0] = rng.uniform(5.0, 100.0, size=(250, 10))
    pos[:, :, 1] = rng.uniform(5.0, 63.0, size=(250, 10))
    speed, accel, _ = compute_kinematics_strided(pos, fps=DEFAULT_FPS)
    nearest = voronoi_nearest_player(build_pitch_grid(nx=21, ny=14), pos[0])
    print(f"[Spatial] Speed: {speed.shape}, Accel: {accel.shape}, Voronoi: {nearest.shape}")

    struct_arr = np.zeros(speed.shape[0] * speed.shape[1], dtype=TRACKING_DTYPE)
    idx = 0
    for t in range(speed.shape[0]):
        for n in range(speed.shape[1]):
            struct_arr[idx] = (
                t + 1, (t + 1) * 40, n + 1,
                pos[t + 1, n, 0], pos[t + 1, n, 1],
                speed[t, n], accel[t, n], n < 5,
            )
            idx += 1

    m_zones, k_zones = 6, 4
    shoot_p = rng.uniform(0.01, 0.25, size=(m_zones, k_zones))
    goal_p = rng.uniform(0.05, 0.45, size=(m_zones, k_zones))
    trans_p = rng.dirichlet(np.ones(m_zones * k_zones), size=(m_zones, k_zones)).reshape(
        m_zones, k_zones, m_zones, k_zones
    )
    xt_grid = solve_xt_markov(shoot_p, goal_p, 1.0 - shoot_p, trans_p)
    pass_edges = np.array([
        [30.0, 20.0, 55.0, 34.0, 14.0],
        [55.0, 34.0, 82.0, 40.0, 9.0],
        [40.0, 50.0, 75.0, 30.0, 6.0],
    ])

    with tempfile.TemporaryDirectory() as tmpdir:
        h5_path = os.path.join(tmpdir, "season_25hz.h5")
        png_path = os.path.join(tmpdir, "dashboard.png")
        write_tracking_hdf5(h5_path, struct_arr)
        render_dashboard(xt_grid, pass_edges, png_path)
        print(f"[xT/Viz] Max xT: {xt_grid.max():.4f}, HDF5: {os.path.exists(h5_path)}, PNG: {os.path.exists(png_path)}")


def _demo_fatigue_and_net() -> None:
    fatigue_df = pd.DataFrame({
        "match_id": ["M_001"] * 6,
        "player_id": ["H1", "H1", "H1", "H2", "H2", "H2"],
        "timestamp_ms": [0, 1000, 2000, 0, 1000, 2000],
        "x": [20.0, 26.0, 33.0, 50.0, 54.0, 58.0],
        "y": [30.0, 32.0, 35.0, 25.0, 25.0, 26.0],
        "speed": [6.0, 7.0, 6.5, 4.0, 4.2, 3.8],
    })
    summary = compute_fatigue_from_pandas(fatigue_df)
    print("[Fatigue] Summary rows:", len(summary))

    model = SpatioTemporalFatigueNet(input_dim=5, hidden_dim=32)
    pred_dxy, pred_fat = model(torch.randn(8, 25, 5))
    print(f"[Net] Trajectory: {tuple(pred_dxy.shape)}, Fatigue: {tuple(pred_fat.shape)}")


def main() -> None:
    rng = np.random.default_rng(42)
    _demo_events_and_tracking(rng)
    _demo_xg_and_spatial(rng)
    _demo_fatigue_and_net()


if __name__ == "__main__":
    main()
