import os
import tempfile
import numpy as np
import pandas as pd
import pytest
import torch

from sports_analytics import (
    PitchCoordinateError,
    Player,
    Team,
    BallEvent,
    Match,
    synchronize_events_with_tracking,
    fit_logit_and_calibrate_xg,
    compute_kinematics_strided,
    voronoi_nearest_player,
    build_pitch_grid,
    TRACKING_DTYPE,
    write_tracking_hdf5,
    read_tracking_hdf5,
    solve_xt_markov,
    render_dashboard,
    SpatioTemporalFatigueNet,
    compute_fatigue_from_pandas,
)


def test_unit1_oop_and_sync():
    home = Team("H", "Home", True)
    away = Team("A", "Away", False)
    home.add_player(Player("P1", "Player 1", "H", 10))
    match = Match("M1", home, away)
    ev = BallEvent("E1", 1000, "M1", "H", "P1", "pass", 50.0, 30.0)
    match.add_event(ev)

    with pytest.raises(PitchCoordinateError):
        BallEvent("E2", 1200, "M1", "H", "P1", "shot", 110.0, 34.0)

    tr = pd.DataFrame([{"timestamp_ms": 1020, "player_id": "P1", "x": 50.5, "y": 30.2}])
    synced = synchronize_events_with_tracking(match.events_to_dataframe(), tr)
    assert len(synced) == 1
    assert np.isclose(synced.loc[0, "x"], 50.5)


def test_unit2_xg_calibration():
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "distance": rng.uniform(6.0, 30.0, n),
        "angle": rng.uniform(0.1, 1.1, n),
        "body_part": rng.choice(["foot", "head"], n),
        "defender_pressure": rng.uniform(0.0, 1.0, n),
        "is_goal": rng.binomial(1, 0.25, n),
    })
    res = fit_logit_and_calibrate_xg(df)
    assert 0.0 <= res["brier_score"] <= 1.0
    assert "odds_ratio" in res["odds_ratios"].columns


def test_unit3_kinematics_and_voronoi():
    pos = np.zeros((10, 4, 2), dtype=np.float64)
    pos[:, 0, 0] = np.arange(10) * 0.4  # 10 m/s at 25 Hz
    speed, accel, _ = compute_kinematics_strided(pos, fps=25.0)
    assert speed.shape == (8, 4)
    assert np.allclose(speed[:, 0], 10.0)

    grid = build_pitch_grid(nx=5, ny=4)
    nearest = voronoi_nearest_player(grid, pos[0])
    assert nearest.shape == (20,)


def test_unit4_hdf5_xt_viz():
    arr = np.zeros(5, dtype=TRACKING_DTYPE)
    arr["frame_id"] = np.arange(1, 6)
    with tempfile.TemporaryDirectory() as tmp:
        h5_f = os.path.join(tmp, "test.h5")
        png_f = os.path.join(tmp, "dash.png")
        write_tracking_hdf5(h5_f, arr)
        loaded = read_tracking_hdf5(h5_f)
        assert len(loaded) == 5

        shoot = np.full((3, 2), 0.1)
        goal = np.full((3, 2), 0.2)
        move = np.full((3, 2), 0.9)
        trans = np.full((3, 2, 3, 2), 1.0 / 6.0)
        xt = solve_xt_markov(shoot, goal, move, trans)
        assert xt.shape == (3, 2)
        assert np.all(xt > 0)

        render_dashboard(xt, np.array([[10.0, 10.0, 40.0, 30.0, 5.0]]), png_f)
        assert os.path.exists(png_f)


def test_unit5_fatigue_and_net():
    df = pd.DataFrame({
        "match_id": ["M1", "M1"],
        "player_id": ["P1", "P1"],
        "timestamp_ms": [0, 1000],
        "x": [10.0, 16.0],
        "y": [20.0, 20.0],
        "speed": [6.0, 6.0],
    })
    out = compute_fatigue_from_pandas(df)
    assert np.isclose(out.loc[0, "total_distance_m"], 6.0)
    assert np.isclose(out.loc[0, "hsr_distance_m"], 6.0)

    net = SpatioTemporalFatigueNet()
    dxy, fat = net(torch.randn(4, 15, 5))
    assert dxy.shape == (4, 2)
    assert fat.shape == (4,)
