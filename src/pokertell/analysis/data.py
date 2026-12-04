"""Session registry and round-specific modeling tables.

Each analysis round z-scores behavior per player over exactly the sessions
that round used (round 1: four sessions; round 2: all eight), matching how
the numbers were produced at the time. Works against data/features or a
released copy whose player names are pseudonymized: nothing here depends
on a player's name, and the primary player is the one with the most
covered decisions.
"""

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pokertell.behavior.events import EVENT_FEATURES
from pokertell.behavior.face import FACE_FEATURES
from pokertell.behavior.features import zscore_per_player
from pokertell.behavior.pose import POSE_FEATURES

FACE_POSE = FACE_FEATURES + POSE_FEATURES
BEHAVIOR = FACE_FEATURES + POSE_FEATURES + EVENT_FEATURES
MIN_COVERAGE = 0.5
MIN_EMBED_FRAMES = 4


@dataclass(frozen=True)
class Session:
    video_id: str
    label: str
    round: int


# Chronological. Round 1 = the four sessions of the iteration 4
# preregistration; round 2 added the other four (docs/prereg_round2.md).
SESSIONS = [
    Session("5VALaTpNrdE", "Oct 2025", 2),
    Session("VGg7LLUcn80", "Dec 2025", 2),
    Session("loAuriiBRCk", "Feb 2026", 1),
    Session("7LvKM-5YNUU", "Mar 2026", 2),
    Session("CyQRb173NfA", "Apr 2026", 1),
    Session("ObmthwbEXCI", "Jul 2026 (a)", 1),
    Session("osFhAW7BFMs", "Jul 2026 (b)", 1),
    Session("gOwrkUXU2xo", "Jul 2026 (c)", 2),
]
ROUND1 = [s.video_id for s in SESSIONS if s.round == 1]
ALL = [s.video_id for s in SESSIONS]
LABEL = {s.video_id: s.label for s in SESSIONS}

# Behavior tables at each stage of the identity-hygiene arc (Figure 2), kept
# as shards under data/features. Stage 3 equals the final tables.
ARC_SESSIONS = ["loAuriiBRCk", "osFhAW7BFMs"]
ARC_STAGES = [
    ("polluted", {"loAuriiBRCk": "shards_iter3", "osFhAW7BFMs": "shards_iter3"}),
    ("distractors", {"loAuriiBRCk": "shards_iter3_fixed", "osFhAW7BFMs": "shards_iter3"}),
    ("verified", {"loAuriiBRCk": "shards_iter4", "osFhAW7BFMs": "shards_iter4"}),
]


def _behavior(features: Path, session: str, shard_dir: str | None) -> pd.DataFrame:
    if shard_dir is None:
        return pd.read_csv(features / f"{session}.behavior.csv")
    files = sorted(glob.glob(str(features / shard_dir / f"{session}_bs*.behavior.csv")))
    if not files:
        raise FileNotFoundError(f"no shards for {session} in {features / shard_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_round(
    features: Path,
    sessions: list[str],
    shards: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Decisions left-joined with behavior, z-scored per player over `sessions`."""
    shards = shards or {}
    dec = pd.concat(
        [pd.read_csv(features / f"{s}.decisions.csv") for s in sessions], ignore_index=True
    )
    beh = pd.concat(
        [_behavior(features, s, shards.get(s)) for s in sessions], ignore_index=True
    )
    df = dec.merge(
        beh.drop(columns=["t_start", "window_s", "n_frames"], errors="ignore"),
        on=["hand_id", "player", "t_end"],
        how="left",
    )
    return zscore_per_player(df, [c for c in BEHAVIOR if c in df.columns])


def labeled(df: pd.DataFrame, target: str) -> pd.DataFrame:
    return df[df[target].notna()].copy()


def covered(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Labeled decisions whose face or pose coverage clears the threshold."""
    lab = labeled(df, target)
    ok = (lab["face_coverage"].fillna(0) >= MIN_COVERAGE) | (
        lab["pose_coverage"].fillna(0) >= MIN_COVERAGE
    )
    return lab[ok].copy()


def with_embeddings(features: Path, df: pd.DataFrame, sessions: list[str]) -> tuple:
    """Inner-join DINOv2 window embeddings (>= MIN_EMBED_FRAMES embedded frames)."""
    emb = pd.concat(
        [pd.read_csv(features / f"{s}.embeddings.csv") for s in sessions], ignore_index=True
    )
    emb = emb[emb["n_embedded"] >= MIN_EMBED_FRAMES]
    cols = [c for c in emb.columns if c.startswith("e_")]
    out = df.merge(emb.drop(columns=["t_start"]), on=["hand_id", "player", "t_end"], how="inner")
    return out, cols


def primary_player(df: pd.DataFrame) -> str:
    return str(df["player"].value_counts().idxmax())


def session_summary(hands_dir: Path | None, features: Path) -> pd.DataFrame:
    """Hours, snapshots and hands per session.

    Read from the hand-history files when present; otherwise from the
    sessions.csv shipped with the released feature tables.
    """
    if hands_dir is not None and (hands_dir / f"{ALL[0]}.snapshots.jsonl").exists():
        rows = []
        for s in ALL:
            n_snap, last_t = 0, 0.0
            with open(hands_dir / f"{s}.snapshots.jsonl") as f:
                for line in f:
                    if line.strip():
                        n_snap += 1
                        last_t = json.loads(line)["t"]
            with open(hands_dir / f"{s}.hands.jsonl") as f:
                n_hands = sum(1 for line in f if line.strip())
            rows.append(
                {"session_id": s, "hours": last_t / 3600, "snapshots": n_snap, "hands": n_hands}
            )
        return pd.DataFrame(rows)
    return pd.read_csv(features / "sessions.csv")
