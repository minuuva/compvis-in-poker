"""Pseudonymized derived tables for public deposit.

`pokertell export-release OUT` writes everything `pokertell paper-numbers`
needs except the DINOv2 window embeddings, which are representations of
face crops and are not released. Player screen names are replaced by
stable pseudonyms (P01, P02, ... by decision count); session video IDs,
hand IDs, and timestamps are kept so every row can be checked against the
public broadcast. Pseudonymization, not anonymization: the footage is
public, players are identifiable in it, and the repository's seat maps
use screen names.
"""

import shutil
from pathlib import Path

import pandas as pd

from pokertell.analysis import data as D

RELEASE_README = """\
# Derived feature tables

Derived per-decision tables behind the paper's analyses: eight Hustler
Casino Live cash-game sessions (Oct 2025 to Jul 2026), one row per player
decision. No video, frames, face crops, landmarks, or embeddings are
included.

Files
- sessions.csv: per-session hours, game-state snapshots, assembled hands.
- <video_id>.decisions.csv: game state, betting features, decision timing,
  Monte Carlo equity labels (equity_mc, strength_class, is_weak, is_bluff),
  and the broadcast's own displayed equity where shown (equity_broadcast).
- <video_id>.behavior.csv: window-level face, pose, and event-detector
  features before per-player z-scoring, with face_coverage/pose_coverage.
- shards_iter3/, shards_iter3_fixed/, shards_iter4/: behavior tables for two
  sessions at each stage of the identity-hygiene arc (paper Figure 2).

Identifiers
- player: pseudonym (P01 = most decisions). The mapping is not part of
  this deposit, but the code repository's seat maps and preregistrations
  use broadcast screen names, so pseudonyms are not a privacy guarantee.
- hand_id: "<YouTube video id>#<hand index>"; t_start/t_end are seconds
  into that video.

Reproduce (from a checkout of
https://github.com/minuuva/compvis-in-poker):
    pokertell paper-numbers --features <this directory>
DINOv2 probe results need the window embeddings, which are not released;
every other number in the paper regenerates from these tables.

License: CC BY 4.0. Source footage belongs to its broadcaster and is not
redistributed.
"""


def pseudonyms(features: Path) -> dict[str, str]:
    counts = pd.concat(
        [pd.read_csv(features / f"{s}.decisions.csv", usecols=["player"]) for s in D.ALL]
    )["player"].value_counts()
    beh_players = set()
    for s in D.ALL:
        beh_players |= set(pd.read_csv(features / f"{s}.behavior.csv", usecols=["player"]).player)
    names = list(counts.index) + sorted(beh_players - set(counts.index))
    return {name: f"P{i + 1:02d}" for i, name in enumerate(names)}


def _rewrite(src: Path, dst: Path, mapping: dict[str, str]) -> None:
    df = pd.read_csv(src)
    unknown = set(df["player"].dropna()) - set(mapping)
    if unknown:
        raise ValueError(f"{src.name}: players without pseudonym: {sorted(unknown)}")
    df["player"] = df["player"].map(mapping)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)


def export(features: Path, hands_dir: Path, out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    mapping = pseudonyms(features)
    for s in D.ALL:
        for kind in ("decisions", "behavior"):
            _rewrite(features / f"{s}.{kind}.csv", out / f"{s}.{kind}.csv", mapping)
    shard_dirs = {d for _, stage in D.ARC_STAGES for d in stage.values()}
    for d in sorted(shard_dirs):
        for s in D.ARC_SESSIONS:
            for f in sorted((features / d).glob(f"{s}_bs*.behavior.csv")):
                _rewrite(f, out / d / f.name, mapping)
    D.session_summary(hands_dir, features).to_csv(out / "sessions.csv", index=False)
    (out / "README.md").write_text(RELEASE_README)
    return out
