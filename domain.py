from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List
import pandas as pd

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
DEFAULT_FPS = 25.0
MAX_PLAYER_SPEED_MPS = 12.5
HIGH_SPEED_RUNNING_MPS = 5.5
TOTAL_DIST_NORM_M = 11000.0
HSR_DIST_NORM_M = 1200.0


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
