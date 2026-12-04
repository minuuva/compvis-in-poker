"""Publication figures, drawn from results/paper_numbers.json. From the repo root:

    uv run pokertell paper-numbers                # computes every number
    uv run python paper/figures/make_figures.py   # draws the figures

Nothing here is typed by hand: every plotted value is read from the JSON
that `pokertell paper-numbers` writes from the derived feature tables.
"Pooled" is the earlier preprint's metric (one AUC over predictions concatenated across
folds); "session-stratified" compares positive and negative decisions from
the same session only (pokertell.analysis.stats.stratified_auc).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path(__file__).parent
RESULTS = Path(__file__).resolve().parents[2] / "results" / "paper_numbers.json"
INK = "#1a1e24"
MUTED = "#6b7280"
ACCENT = "#2563a8"
CONFIRM = "#b0413e"
BAND = "#d9dde3"

LABELS = {
    "5VALaTpNrdE": "Oct 2025", "VGg7LLUcn80": "Dec 2025", "loAuriiBRCk": "Feb 2026",
    "7LvKM-5YNUU": "Mar 2026", "CyQRb173NfA": "Apr 2026", "ObmthwbEXCI": "Jul 2026 (a)",
    "osFhAW7BFMs": "Jul 2026 (b)", "gOwrkUXU2xo": "Jul 2026 (c)",
}
ORDER = list(LABELS)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="x", color="#e6e8ec", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def two_metric_forest(ax, rows, zero):
    """rows: (label, block, emphasize). Pooled filled above, stratified hollow below."""
    ys = list(range(len(rows), 0, -1))
    for y, (_, b, emph) in zip(ys, rows):
        color = CONFIRM if emph else ACCENT
        lo, hi = b["delta_ci"]
        ax.plot([lo, hi], [y + 0.14] * 2, color=color, linewidth=2, solid_capstyle="round")
        ax.plot(b["delta"], y + 0.14, "o", color=color, markersize=6, zorder=3)
        lo, hi = b["delta_strat_ci"]
        ax.plot([lo, hi], [y - 0.14] * 2, color=color, linewidth=1, alpha=0.7)
        ax.plot(b["delta_strat"], y - 0.14, "D", markersize=5, zorder=3,
                markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.3)
    ax.axvline(zero, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    handles = [
        Line2D([], [], color=INK, marker="o", linewidth=2, label="pooled"),
        Line2D([], [], color=INK, marker="D", markerfacecolor="white", linewidth=1,
               label="session-stratified"),
    ]
    ax.legend(handles=handles, fontsize=6.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.35, -0.2), ncol=2)
    ax.tick_params(labelsize=7)
    style(ax)


def artifact_arc(R):
    names = [
        "Polluted attribution\n(no identity checks)",
        "Distractors added\n(wrong positive ref remains)",
        "Verified enrollment\n(fully cleaned)",
    ]
    rows = [(f"{n}\nn={b['n']}", b, False) for n, b in zip(names, R["arc"])]
    rows.append((f"Preregistered test\n(4 sessions, held out)\nn={R['r1']['primary']['n']}",
                 R["r1"]["primary"], True))
    fig, ax = plt.subplots(figsize=(3.5, 3.4))
    two_metric_forest(ax, rows, 0.0)
    ax.set_xlabel("delta AUC over betting (95% CI)", fontsize=7)
    save(fig, "artifact_arc")


def sensitivity_forest(R):
    a = R["r1"]["arms"]
    rows = [
        (f"Preregistered, L2 C=1 (n={R['r1']['primary']['n']})", R["r1"]["primary"], True),
        ("L2, C=0.1", a["l2_c0.1"], False),
        ("L2, C=0.01", a["l2_c0.01"], False),
        ("L1, C=0.5", a["l1_c0.5"], False),
        ("L1, C=0.1", a["l1_c0.1"], False),
        ("Per player-session z-scores", a["player_session_z"], False),
        (f"Primary player only (n={a['within_person']['n']})", a["within_person"], False),
        ("Event detectors (secondary)", a["events_only"], False),
        ("All behavioral (secondary)", a["all_behavior"], False),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 3.9))
    two_metric_forest(ax, rows, 0.0)
    ax.set_xlabel("delta AUC over betting, LOSO (95% CI)", fontsize=7)
    save(fig, "sensitivity_forest")


def chance_bands(R):
    """Observed statistic against its own permutation null, both metrics."""
    rows = [
        (f"Cross-session, round 1 (n={R['r1']['n_covered']})", R["r1"]["beh_only_loso_perm"]),
        (f"Cross-session, 8 sessions (n={R['r2']['n_covered']})", R["r2"]["beh_only_loso_perm"]),
        ("Within-session, preregistered split", R["r2"]["within_exact_perm"]),
        (f"Within-session, {R['config']['n_seeds']} splits averaged",
         R["r2"]["within_seeds_perm"]),
        (f"DINOv2 probe, cross-session (n={R['dino']['n']})", R["dino"]["probe_loso_perm"]),
        ("DINOv2 probe, within-session", R["dino"]["probe_within_perm"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    ys = list(range(len(rows), 0, -1))
    for ax, kind, title in zip(axes, ["pooled", "stratified"],
                               ["pooled AUC", "session-stratified AUC"]):
        for y, (_, pr) in zip(ys, rows):
            q = pr[kind]
            ax.plot([q["null_lo"], q["null_hi"]], [y, y], color=BAND, linewidth=7,
                    solid_capstyle="butt")
            ax.plot([q["null_mean"]] * 2, [y - 0.22, y + 0.22], color=MUTED, linewidth=1.2)
            sig = q["p_two_sided"] < 0.05
            ax.plot(q["observed"], y, "o", color=CONFIRM if sig else ACCENT, markersize=6,
                    zorder=3)
        ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("AUC (is_weak)", fontsize=8)
        ax.tick_params(labelsize=8)
        style(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=8)
    handles = [
        Line2D([], [], color=BAND, linewidth=7, label="permutation null, central 95%"),
        Line2D([], [], color=MUTED, linewidth=1.2, label="null mean"),
        Line2D([], [], color=CONFIRM, marker="o", linestyle="", label="observed, two-sided p < 0.05"),
        Line2D([], [], color=ACCENT, marker="o", linestyle="", label="observed, p >= 0.05"),
    ]
    fig.legend(handles=handles, fontsize=7, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"chance_bands.{ext}", dpi=200)
    plt.close(fig)


def per_session(R):
    w = R["r2"]["within_exact"]["per_session"]
    c = R["r2"]["beh_only_loso"]["per_session"]
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ys = list(range(len(ORDER), 0, -1))
    for y, s in zip(ys, ORDER):
        ax.plot([c[s]["auc"], w[s]["auc"]], [y, y], color=BAND, linewidth=1.5, zorder=1)
        ax.plot(w[s]["auc"], y, "o", color=ACCENT, markersize=6, zorder=3)
        ax.plot(c[s]["auc"], y, "s", color=CONFIRM, markersize=5, zorder=3)
    ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{LABELS[s]} ({w[s]['n_pos']}/{w[s]['n']})" for s in ORDER], fontsize=7.5)
    ax.set_xlabel("behavior-only AUC within each session", fontsize=8)
    ax.tick_params(labelsize=8)
    handles = [
        Line2D([], [], color=ACCENT, marker="o", linestyle="", label="within-session CV"),
        Line2D([], [], color=CONFIRM, marker="s", linestyle="", label="other 7 sessions"),
    ]
    style(ax)
    fig.legend(handles=handles, fontsize=7, frameon=False, loc="lower center", ncol=2,
               columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"per_session.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    R = json.loads(RESULTS.read_text())
    artifact_arc(R)
    sensitivity_forest(R)
    chance_bands(R)
    per_session(R)
    print("wrote", sorted(p.name for p in OUT.glob("*.p*")))
