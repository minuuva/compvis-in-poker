<p align="center">
  <a href="media/demo_5VALaTpNrdE_0120.mp4"><img src="media/demo.gif" alt="Annotated demo overlay: identity-gated face tracking, gaze vector, wrist path, live event tags, and held-out model probabilities rendered over a broadcast poker decision" width="960"></a>
</p>
<p align="center"><em>The demo renderer on a river decision from the October 2025 session: identity-gated face attribution with its re-identification score, MediaPipe landmarks, gaze vector, acting-wrist path, live event tags, and held-out model probabilities, rendered over the source broadcast. Click for the <a href="media/demo_5VALaTpNrdE_0120.mp4">full clip</a>.</em></p>

# Poker Tells Do Not Transfer Across Sessions: A Preregistered Test of MediaPipe and DINOv2 Features on Broadcast Video

Televised poker commentary and a 2026 broadcast "AI bluff detector"
popularized the claim that nonverbal behavior reveals hand strength on
camera. This repository holds the pipeline, analysis code, seat maps,
audit tooling, and frozen preregistrations behind a paper that tests
that claim end to end: does adding automatically extracted nonverbal
behavior improve prediction of hand strength over the betting action
alone, evaluated out of session, on public footage?

Every number in the paper is computed from committed code
(`pokertell paper-numbers`). The paper supersedes an earlier preprint on
the same data and corrects it where an audit found problems; see
[Corrections to the earlier preprint](#corrections-to-the-earlier-preprint).

## Findings

- **A preregistered replication failed.** With the analysis frozen
  before the new footage was downloaded, face and pose features change
  out-of-session AUC by -0.075 (95% CI [-0.134, -0.020], n=292). The
  delta is negative in every held-out session and under a
  session-stratified metric (-0.092, [-0.155, -0.029]).
- **No variant transfers.** No penalty, feature set, normalization, or
  learned representation turns the out-of-session delta positive. An
  exploratory round 1 finding that behavior-only models rank held-out
  sessions below chance (0.349 against a calibrated chance level of
  0.486, two-sided p = 0.012) is not confirmed by the preregistered
  eight-session rerun (0.430, p = 0.18).
- **An identity-contamination artifact manufactured a positive result.**
  Under progressively stricter face-attribution hygiene, an apparent
  effect rose from +0.044 to a nominally resolvable +0.094 (95% CI
  [+0.005, +0.181]) and vanished (+0.008, [-0.057, +0.074]) once every
  enrolled reference face was verified. The spurious effect came from
  frames in which a lookalike neighbor was silently credited to the
  tracked player.
- **Chance is not 0.5 for pooled cross-validated AUC.** When sessions
  differ in base rate, pooling predictions across folds moves chance in
  both directions: a model with no features scores 0.420 under
  leave-one-session-out pooling and 0.533 under per-session
  cross-validation pooled across sessions. Every claim is
  tested against a permutation null that reruns the identical pipeline.
- **Within-session signal is weak, not resolved.** The preregistered
  within-session statistic (0.587) exceeds its calibrated chance level on
  the registered fold assignment (null mean 0.511, two-sided p = 0.040),
  but not averaged over fold assignments (p = 0.052) or when only
  decisions from the same session are compared (p = 0.18).
- **A learned representation does not change the answer.** A
  preregistered frozen DINOv2 probe adds +0.011 over betting action out
  of session (CI [-0.083, +0.105], n=257), and is null within sessions
  too.
- **Decision timing is bounded.** Tank duration, the most cited tell,
  needs no camera and adds at most +0.006 AUC over betting action at
  n=4,815.

The conclusion: identity hygiene and calibrated chance levels, not
feature engineering, are the binding methodological risks for
behavioral video datasets built on multi-person footage, and behavioral
hand-strength models of this class do not transfer across sessions.

## Corrections to the earlier preprint

An earlier preprint on this project (Zenodo, July 2026,
[doi:10.5281/zenodo.21687440](https://doi.org/10.5281/zenodo.21687440))
is superseded by the paper. The full list of differences is in the
paper's appendix; the claims that changed:

- The within-session result was reported as resolved because its
  bootstrap CI excluded 0.5. Chance under that scheme is not 0.5;
  calibrated, it is weak.
- The below-chance cross-session result ("an inversion, not noise") was
  exploratory and is not confirmed on eight sessions.
- The earlier preprint did not disclose that the enrollment fix preceding the
  preregistered test had already collapsed the development-session
  estimate, or that two of the four test sessions were development
  sessions.
- The earlier preprint's regularization arms compared a penalized full model
  with the unpenalized baseline. With shared penalties no arm is
  positive, and L1 is not the worst.
- "No feature keeps its sign across sessions" is what noise produces
  here (probability 0.26); it is no longer offered as evidence of
  session-specific signs.
- The DINOv2 within-session score is consistent with its permutation
  null; the "capacity lesson" reading is withdrawn.
- The claim that the betting baseline scores 0.75 within session did
  not reproduce (0.604 within vs 0.581 across) and is removed, as is the
  observed-power statement.
- Related work now covers prior automated poker-tell studies and the
  broadcast tool's developer's later report; the derived tables are
  deposited (pseudonymized) with the paper on Zenodo.

## Data

Eight complete Hustler Casino Live cash-game sessions (October 2025 to
July 2026, 46.8 hours) featuring one high-volume player in all eight.
The stream exposes hole cards in its graphics, providing ground truth
without any inference from behavior. The pipeline reduces the footage to
a labeled decision-level dataset:

| Stage | Count |
|---|---|
| Hours of broadcast | 46.8 |
| Game-state snapshots (1 Hz OCR) | 160,753 |
| Assembled hands | 1,461 |
| Decision windows | 12,417 |
| Decisions with Monte Carlo equity labels | 9,801 |
| Camera-covered decisions entering ablations | 494 |

The last row is the honest cost of broadcast footage: behavior can be
measured only when the camera shows the player, and coverage is set by
the broadcast director, not by the researcher. Raw footage stays local
and is never committed or redistributed. The derived per-decision tables
(betting features, labels, window-level behavioral summaries) are
deposited with the paper on Zenodo with player names pseudonymized;
`pokertell export-release` rebuilds that deposit from `data/features`.

## Pipeline

```mermaid
flowchart LR
    A[Session video] --> B[Game state<br>ROI OCR + card templates<br>hand-history state machine]
    A --> C[Behavior<br>identity-gated MediaPipe<br>face + pose + events]
    A --> I[Embeddings<br>frozen DINOv2 crops<br>round 2]
    B --> D[Labels<br>equity from exposed<br>hole cards -> 6 classes]
    B --> E[Betting baseline<br>features]
    C --> F[Behavioral features<br>z-scored per player]
    D --> G[Ablation<br>baseline vs baseline+behavior<br>leave-one-session-out]
    E --> G
    F --> G
    I --> G
    G --> H[Report + demo overlay]
```

The unit of analysis is one player decision: the window from
action-on-player to action-committed. Each stage is a CLI subcommand,
and later stages resume from checkpoints:

| Command | What it does |
|---|---|
| `pokertell extract-state VIDEO` | Region-cropped PP-OCRv6 OCR and card template matching into per-second game-state snapshots |
| `pokertell assemble SNAPSHOTS` | State machine that folds snapshots into hands and decision windows |
| `pokertell label` | Monte Carlo equity versus a random hand (deterministic seeds), six strength classes, `is_weak` and `is_bluff` targets |
| `pokertell extract-behavior VIDEO HANDS SEATS` | Identity-gated MediaPipe face and pose features plus six leakage-reviewed event detectors per decision window |
| `pokertell embed VIDEO HANDS SEATS` | Frozen DINOv2 ViT-S/14 embeddings of identity-gated face and pose crops (round 2, `embed` extra) |
| `pokertell train` | Leave-one-session-out baselines and ablations with hand-grouped bootstrap 95% CIs |
| `pokertell demo VIDEO --hand-id ID --t-end T` | Renders one decision window as the annotated overlay clip shown above |
| `pokertell paper-numbers` | Recomputes every number, table, and permutation null in the paper from the derived tables; writes `results/paper_numbers.json` and the manuscript's LaTeX macros |
| `pokertell export-release OUT` | Writes the pseudonymized derived tables deposited with the paper (no video, face crops, or embeddings) |

Identity attribution follows the protocol documented in the paper:
deterministic position-bounded reference enrollment, visual
verification of every enrolled patch, a per-session sweep that
registers every above-threshold non-target face as a distractor, and
margin-based best-candidate matching. Per-session seat maps with
verified references and registered distractors live in
`configs/seats/`.

## Design decisions that matter

- **Per-player baselines.** Tells are player-specific, so every
  behavioral feature is z-scored against that player's own
  distribution.
- **Leakage guards.** Behavioral columns can never encode bet size:
  wrist smoothness metrics are amplitude-invariant by construction, and
  the event detectors are rates, fractions, ratios, or shoulder-width
  geometry. Whole sessions go to one side of every split, and CIs are
  bootstrapped at the hand level so correlated decisions within a hand
  never narrow an interval.
- **The betting-only baseline is the bar.** A behavioral model is only
  as interesting as its delta over position, sizing, pot odds, street,
  action history, and timing.
- **Simple analysis models on purpose.** With hundreds of covered
  decisions, anything more flexible than a linear probe would mostly
  measure its own variance; readable coefficients are also what make
  the per-session sign-flip analysis possible.

## The demo renderer

`pokertell demo` renders one decision window with the pipeline's full
view burned on top: the assembled game state with a decision clock, the
face attribution box with its live re-identification score, landmark
contours with gaze and head-direction vectors, event tags as they fire,
a One-Euro smoothed trail of the acting wrist, the window's behavioral
z-scores against the player's own baseline, the held-out six-class
strength distribution, and P(is_bluff) for the betting baseline next to
baseline plus behavior. The clip freezes on a hole-card and equity
reveal. The strength panel is deliberately uncalibrated held-out
output.

```
pokertell demo data/raw/5VALaTpNrdE.mp4 --hand-id "5VALaTpNrdE#0120" --t-end 19029
```

## Installation

Requires Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/), and
ffmpeg.

```sh
uv sync                 # core pipeline + dev tools
uv sync --extra ocr     # adds PaddleOCR (heavy; needed for extract-state)
uv sync --extra embed   # adds torch for the DINOv2 arm
uv run pytest           # unit tests
uv run pokertell --help # pipeline stages
```

MediaPipe models download automatically on first use.

## Preregistration and reproducibility

Both confirmatory rounds were frozen in committed preregistration
documents before any new footage was downloaded, with the results
appended afterward exactly as specified. Each now ends with a dated
post-publication audit note; the frozen text above it is unchanged.

- [docs/prereg_iteration4.md](docs/prereg_iteration4.md): the
  replication test of the +0.096 estimate, including the logged session
  substitution and the recorded failure.
- [docs/prereg_round2.md](docs/prereg_round2.md): the DINOv2
  representation probe and the within-session test on eight sessions,
  with the audit's recalibration of the latter.

Every number in the paper regenerates from the derived tables:

```sh
uv run pokertell paper-numbers                # ~20 min on 8 cores (permutation nulls)
uv run python paper/figures/make_figures.py   # figures from results/paper_numbers.json
```

`results/paper_numbers.json` is committed, so the numbers can be checked
without rerunning. Against the public deposit, run
`pokertell paper-numbers --features <deposit directory>`; the DINOv2
results need the window embeddings, which are face representations and
are not released.

The full development history, including the timestamped
preregistration commits and the artifact's discovery, is in the original
repository,
[minuuva/poker-computer-vision](https://github.com/minuuva/poker-computer-vision),
which also holds the earlier preprint's code.

## Repo layout

```
src/pokertell/
  ingest/      session download wrapper
  gamestate/   ROI crops, HUD OCR, card templates, hand-history state machine
  behavior/    face blendshapes, pose, event detectors, DINOv2 embeddings
  labels/      Monte Carlo equity -> strength classes
  models/      betting baseline features, ablation trainer
  eval/        grouped splits, ablation metrics, calibration
  analysis/    every paper number: stratified AUC, permutation nulls, release export
  demo/        overlay renderer and held-out demo probabilities
configs/       per-show ROI layouts, card templates, per-session seat maps
docs/          frozen preregistrations with logged results and audit notes
results/       paper_numbers.json, the computed results behind the paper
paper/         LaTeX source; every number is a macro from paper/numbers.tex
media/         demo clip and README assets (excluded from source archives)
tests/         unit tests for all pure logic
data/          local only, gitignored (see data/README.md)
```

## Paper

Minwoo Choi, "Poker Tells Do Not Transfer Across Sessions: A
Preregistered Test of MediaPipe and DINOv2 Features on Broadcast
Video," University of Virginia, 2026. Zenodo preprint (DOI added here
once published). The LaTeX source is in [paper/](paper/).

## License

Code is MIT-licensed (see [LICENSE](LICENSE)). The paper and the
deposited derived tables are CC BY 4.0. Broadcast-derived media in
`media/` and the frame in `paper/figures/demo_frame.jpg` belong to their
rights holder and are not covered by either.

## Ethics

All footage is publicly broadcast with player consent to the stream's
hole-card exposure. Consent to broadcast is not consent to behavioral
analysis, so the analysis is post hoc, the paper does not name the
primary player in its text, and no footage is redistributed beyond the
single annotated frame in the paper and the short demonstration clip
above, reproduced to illustrate the system. The deposited derived tables
use pseudonymized player identifiers and contain no face crops,
landmarks, or embeddings. Hand identifiers and timestamps are kept so
every row can be checked against the public broadcast, and this
repository's seat maps and preregistrations use broadcast screen names,
so the pseudonyms keep names out of the data tables but are not a
privacy guarantee. This is post-hoc analysis of
published broadcasts; it is not built for, and must not be used for,
real-time play.
