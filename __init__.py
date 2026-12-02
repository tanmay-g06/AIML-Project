"""Sports Player Tracking, Expected Threat (xT) & Fatigue Analytics Platform."""

from .domain import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    DEFAULT_FPS,
    MAX_PLAYER_SPEED_MPS,
    HIGH_SPEED_RUNNING_MPS,
    TOTAL_DIST_NORM_M,
    HSR_DIST_NORM_M,
    PitchCoordinateError,
    validate_coordinates,
    Player,
    Team,
    BallEvent,
    Match,
    synchronize_events_with_tracking,
)
from .xg_model import XG_FORMULA, fit_logit_and_calibrate_xg
from .spatial_kinematics import (
    compute_kinematics_strided,
    voronoi_nearest_player,
    build_pitch_grid,
)
from .storage_xt import (
    TRACKING_DTYPE,
    write_tracking_hdf5,
    read_tracking_hdf5,
    solve_xt_markov,
    render_dashboard,
)
from .spark_dl import (
    SpatioTemporalFatigueNet,
    compute_fatigue_from_pandas,
    run_spark_lake_audit,
)

__version__ = "0.1.0"
