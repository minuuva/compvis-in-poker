"""Every number in the paper, computed from the derived feature tables.

    pokertell paper-numbers                 # full run (permutation nulls ~10 min on 8 cores)
    pokertell paper-numbers --quick         # small nulls, for development

Writes results/paper_numbers.json (all estimates, CIs, nulls, per-session
values) and paper/numbers.tex (LaTeX macros the manuscript uses, so no
number is typed by hand). Figures read the JSON
(paper/figures/make_figures.py).

Conventions. AUCs are for is_weak unless stated. "Pooled" is the earlier preprint's metric
(one AUC over predictions concatenated across folds); "stratified" counts
only positive-negative pairs from the same session (stats.stratified_auc).
CIs are 95% hand-grouped bootstrap (2,000 resamples) over fixed
out-of-fold predictions. Permutation nulls rerun the identical pipeline on
labels shuffled among same-size hands within each session
(stats.permute_by_hand).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest, chi2, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from pokertell.analysis import cv
from pokertell.analysis import data as D
from pokertell.analysis import stats as S
from pokertell.behavior.events import EVENT_FEATURES
from pokertell.models.baseline import BETTING_FEATURES, TIMING_FEATURES

T = "is_weak"
N_BOOT = 2000


# ----------------------------------------------------------------- helpers


def _boot(stat, groups, seed=7):
    dist = S.hand_bootstrap(stat, groups, n_boot=N_BOOT, seed=seed)
    return S.ci(dist)


def auc_block(pr: cv.Preds) -> dict:
    y, p, s, g = pr.y.astype(int), pr.p, pr.session, pr.hand
    out = {
        "n": int(len(y)),
        "pooled": S.auc(y, p),
        "pooled_ci": _boot(lambda i: S.auc(y[i], p[i]), g),
        "stratified": S.stratified_auc(y, p, s),
        "stratified_ci": _boot(lambda i: S.stratified_auc(y[i], p[i], s[i]), g),
        "per_session": S.stratum_aucs(y, p, s),
    }
    per = [v["auc"] for v in out["per_session"].values()]
    out["session_mean"] = S.t_interval(np.asarray(per))
    return out


def delta_block(base: cv.Preds, full: cv.Preds) -> dict:
    y, s, g = base.y.astype(int), base.session, base.hand
    pb, pf = base.p, full.p
    pbc, pfc = np.clip(pb, 1e-6, 1 - 1e-6), np.clip(pf, 1e-6, 1 - 1e-6)

    def d_pooled(i):
        return S.auc(y[i], pf[i]) - S.auc(y[i], pb[i])

    def d_strat(i):
        return S.stratified_auc(y[i], pf[i], s[i]) - S.stratified_auc(y[i], pb[i], s[i])

    def d_ll(i):
        return log_loss(y[i], pfc[i], labels=[0, 1]) - log_loss(y[i], pbc[i], labels=[0, 1])

    def d_brier(i):
        return brier_score_loss(y[i], pf[i]) - brier_score_loss(y[i], pb[i])

    all_i = np.arange(len(y))
    per = {}
    for sess in np.unique(s):
        m = s == sess
        per[str(sess)] = S.auc(y[m], pf[m]) - S.auc(y[m], pb[m])
    return {
        "n": int(len(y)),
        "auc_base": S.auc(y, pb),
        "auc_full": S.auc(y, pf),
        "delta": d_pooled(all_i),
        "delta_ci": _boot(d_pooled, g),
        "strat_base": S.stratified_auc(y, pb, s),
        "strat_full": S.stratified_auc(y, pf, s),
        "delta_strat": d_strat(all_i),
        "delta_strat_ci": _boot(d_strat, g),
        "delta_logloss": d_ll(all_i),
        "delta_logloss_ci": _boot(d_ll, g),
        "delta_brier": d_brier(all_i),
        "delta_brier_ci": _boot(d_brier, g),
        "per_session_delta": per,
        "session_mean_delta": S.t_interval(np.asarray(list(per.values()))),
    }


def spearman_block(base: cv.Preds, full: cv.Preds) -> dict:
    y, s, g = base.y, base.session, base.hand

    def rho(p, i):
        return float(spearmanr(y[i], p[i]).correlation)

    def rho_within(p, i):
        num = den = 0.0
        for sess in np.unique(s[i]):
            j = i[s[i] == sess]
            if len(j) > 2:
                num += len(j) * float(spearmanr(y[j], p[j]).correlation)
                den += len(j)
        return num / den

    all_i = np.arange(len(y))
    return {
        "n": int(len(y)),
        "rho_base": rho(base.p, all_i),
        "rho_full": rho(full.p, all_i),
        "delta": rho(full.p, all_i) - rho(base.p, all_i),
        "delta_ci": _boot(lambda i: rho(full.p, i) - rho(base.p, i), g),
        "delta_within": rho_within(full.p, all_i) - rho_within(base.p, all_i),
        "delta_within_ci": _boot(lambda i: rho_within(full.p, i) - rho_within(base.p, i), g),
    }


def _chunks(n: int, k: int) -> list[range]:
    edges = np.linspace(0, n, k + 1).astype(int)
    return [range(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def perm_null(stat_fn, y, sessions, hands, n_perm: int, seed: int, n_jobs: int) -> np.ndarray:
    """Null distribution of stat_fn(y_perm) -> tuple of floats, in parallel."""

    def work(r):
        out = []
        for k in r:
            rng = np.random.default_rng([seed, k])
            out.append(stat_fn(S.permute_by_hand(y, sessions, hands, rng)))
        return out

    parts = Parallel(n_jobs=n_jobs)(delayed(work)(r) for r in _chunks(n_perm, n_jobs * 4))
    return np.asarray([v for part in parts for v in part], dtype=float)


def _pooled_and_strat(pr: cv.Preds) -> tuple[float, float]:
    y = pr.y.astype(int)
    return S.auc(y, pr.p), S.stratified_auc(y, pr.p, pr.session)


def seed_avg_within(df, cols, seeds, make=cv.logreg, y=None) -> tuple[float, float, list]:
    vals = [_pooled_and_strat(cv.within(df, cols, T, make, seed=sd, y=y)) for sd in seeds]
    arr = np.asarray(vals)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean()), vals


def null_report(observed: tuple, null: np.ndarray) -> dict:
    return {
        "pooled": S.permutation_summary(observed[0], null[:, 0]),
        "stratified": S.permutation_summary(observed[1], null[:, 1]),
    }


def sign_table(df: pd.DataFrame, cols: list[str]) -> dict:
    """Per-session behavior-only coefficient signs (the earlier preprint's Table III)."""
    out = {}
    for sess in sorted(df.session_id.unique()):
        d = df[df.session_id == sess]
        m = cv.logreg().fit(d[cols], d[T].astype(int))
        out[sess] = dict(zip(cols, np.sign(m.named_steps["clf"].coef_[0]).astype(int).tolist()))
    return out


def n_consistent(signs: dict, cols: list[str]) -> int:
    return int(sum(len({signs[s][c] for s in signs}) == 1 for c in cols))


def heterogeneity_lrt(df: pd.DataFrame, cols: list[str]) -> dict:
    """LR test of session x feature interactions (unpenalized logistic)."""
    X = SimpleImputer(strategy="median").fit_transform(df[cols])
    X = StandardScaler().fit_transform(X)
    sess = pd.get_dummies(df["session_id"], drop_first=True).to_numpy(dtype=float)
    inter = np.hstack([X * sess[:, [j]] for j in range(sess.shape[1])])
    y = df[T].astype(int).to_numpy()

    def ll(Z):
        m = LogisticRegression(penalty=None, max_iter=20000).fit(Z, y)
        pr = np.clip(m.predict_proba(Z)[:, 1], 1e-12, 1 - 1e-12)
        return float(np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr)))

    reduced = np.hstack([X, sess])
    full = np.hstack([X, sess, inter])
    lr = 2 * (ll(full) - ll(reduced))
    dof = inter.shape[1]
    return {"lr": lr, "df": dof, "p": float(chi2.sf(lr, dof))}


def rezscore_player_session(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby(["player", "session_id"])
    for c in cols:
        mu, sd = g[c].transform("mean"), g[c].transform("std")
        out[c] = (out[c] - mu) / sd.where(sd > 0)
    return out


# ----------------------------------------------------------------- analyses


def run(
    features: Path,
    hands_dir: Path | None,
    n_perm: int = 5000,
    n_perm_within: int = 1000,
    n_seeds: int = 20,
    n_jobs: int = 8,
) -> dict:
    R: dict = {"config": {"n_perm": n_perm, "n_perm_within": n_perm_within,
                          "n_seeds": n_seeds, "n_boot": N_BOOT, "target": T}}
    FP, BET = D.FACE_POSE, BETTING_FEATURES
    seeds = list(range(n_seeds))

    # ---- dataset
    r8 = D.load_round(features, D.ALL)
    cov8 = D.covered(r8, T)
    summ = D.session_summary(hands_dir, features).set_index("session_id")
    primary = D.primary_player(cov8)
    rows = []
    for s in D.SESSIONS:
        d = r8[r8.session_id == s.video_id]
        beh = pd.read_csv(features / f"{s.video_id}.behavior.csv")
        fc = beh.loc[beh.player == primary, "face_coverage"]
        c = cov8[cov8.session_id == s.video_id]
        rows.append({
            "session_id": s.video_id, "label": s.label, "round": s.round,
            "hours": float(summ.loc[s.video_id, "hours"]),
            "snapshots": int(summ.loc[s.video_id, "snapshots"]),
            "hands": int(summ.loc[s.video_id, "hands"]),
            "decisions": int(len(d)), "labeled": int(d["equity_mc"].notna().sum()),
            "covered": int(len(c)), "covered_pos": int(c[T].sum()),
            "covered_base_rate": float(c[T].mean()),
            "primary_face_coverage": float(fc.mean()),
        })
    R["dataset"] = {
        "sessions": rows,
        "primary_share_covered": float((cov8.player == primary).mean()),
        "primary_covered": int((cov8.player == primary).sum()),
    }

    # ---- round 1 (four sessions)
    r1 = D.load_round(features, D.ROUND1)
    cov1 = D.covered(r1, T)
    lab1 = D.labeled(r1, T)
    R["r1"] = {"n_covered": int(len(cov1)), "n_labeled": int(len(lab1)),
               "primary_covered": int((cov1.player == primary).sum())}
    base1 = cv.loso(cov1, BET, T)
    R["r1"]["primary"] = delta_block(base1, cv.loso(cov1, BET + FP, T))
    beh1 = cv.loso(cov1, FP, T)
    R["r1"]["beh_only_loso"] = auc_block(beh1)
    R["r1"]["intercept_loso"] = _pooled_and_strat(cv.loso(cov1.assign(_c=0.0), ["_c"], T))[0]
    y1, s1, h1 = cov1[T].to_numpy(float), cov1.session_id.to_numpy(), cov1.hand_id.to_numpy()
    null = perm_null(lambda yp: _pooled_and_strat(cv.loso(cov1, FP, T, y=yp)),
                     y1, s1, h1, n_perm, 101, n_jobs)
    R["r1"]["beh_only_loso_perm"] = null_report(_pooled_and_strat(beh1), null)

    # sensitivity arms. Both models of a pair share the penalty. the earlier preprint paired a
    # penalized full model with the C=1 baseline, which charges the
    # shrinkage of the betting features to behavior; that comparison is
    # kept as v1_style (earlier-preprint style) for the appendix only.
    arms, v1_style = {}, {}
    for name, make in [("l2_c0.1", lambda: cv.logreg(0.1)), ("l2_c0.01", lambda: cv.logreg(0.01)),
                       ("l1_c0.5", lambda: cv.logreg(0.5, "l1")),
                       ("l1_c0.1", lambda: cv.logreg(0.1, "l1")),
                       ("l1_c0.05", lambda: cv.logreg(0.05, "l1"))]:
        full = cv.loso(cov1, BET + FP, T, make)
        arms[name] = delta_block(cv.loso(cov1, BET, T, make), full)
        v1_style[name] = S.auc(full.y.astype(int), full.p) - S.auc(base1.y.astype(int), base1.p)
    R["r1"]["arms_v1_style"] = v1_style
    zps = D.covered(rezscore_player_session(r1, FP), T)
    arms["player_session_z"] = delta_block(cv.loso(zps, BET, T), cv.loso(zps, BET + FP, T))
    R["r1"]["beh_only_player_session_z"] = auc_block(cv.loso(zps, FP, T))
    prim1 = cov1[cov1.player == primary]
    arms["within_person"] = delta_block(cv.loso(prim1, BET, T), cv.loso(prim1, BET + FP, T))
    arms["events_only"] = delta_block(base1, cv.loso(cov1, BET + EVENT_FEATURES, T))
    arms["all_behavior"] = delta_block(base1, cv.loso(cov1, BET + D.BEHAVIOR, T))
    R["r1"]["arms"] = arms

    # within-session, round 1 (earlier preprint's exact procedure + seed-robust)
    w1 = cv.within(cov1, FP, T)
    R["r1"]["within_exact"] = auc_block(w1)
    p_, s_, vals = seed_avg_within(cov1, FP, seeds)
    R["r1"]["within_seeds"] = {"pooled_mean": p_, "stratified_mean": s_,
                               "pooled_range": [min(v[0] for v in vals), max(v[0] for v in vals)]}

    # sign table and its noise expectation
    signs = sign_table(cov1, FP)
    k_obs = n_consistent(signs, FP)

    def sign_stat(yp):
        d = cov1.assign(**{T: yp})
        return (float(n_consistent(sign_table(d, FP), FP)), 0.0)

    sign_null = perm_null(sign_stat, y1, s1, h1, min(n_perm, 2000), 202, n_jobs)[:, 0]
    lrt = heterogeneity_lrt(cov1, FP)
    lrt_null = perm_null(
        lambda yp: (heterogeneity_lrt(cov1.assign(**{T: yp}), FP)["lr"], 0.0),
        y1, s1, h1, min(n_perm, 2000), 808, n_jobs)[:, 0]
    lrt["p_perm"] = S.permutation_summary(lrt["lr"], lrt_null)["p_upper"]
    lrt["null_mean"] = float(np.mean(lrt_null))
    R["r1"]["signs"] = {
        "table": signs, "n_consistent": k_obs,
        "null_p_zero_consistent": float(np.mean(sign_null == 0)),
        "null_mean_consistent": float(np.mean(sign_null)),
        "analytic_p_zero_consistent": float((1 - 2 * 0.5 ** len(signs)) ** len(FP)),
        "lrt": lrt,
    }

    # timing at full power and continuous targets
    timing = {}
    for tgt in ["is_weak", "is_bluff"]:
        lab_t = D.labeled(r1, tgt)
        b = cv.loso(lab_t, BET, tgt)
        f = cv.loso(lab_t, BET + TIMING_FEATURES, tgt)
        timing[tgt] = delta_block(b, f)
    R["r1"]["timing"] = timing
    eq_cov = cov1[cov1.equity_mc.notna()]
    eq_lab = lab1[lab1.equity_mc.notna()]
    R["r1"]["continuous"] = {
        "face_pose": spearman_block(cv.loso(eq_cov, BET, "equity_mc", cv.ridge, regress=True),
                                    cv.loso(eq_cov, BET + FP, "equity_mc", cv.ridge, regress=True)),
        "timing": spearman_block(
            cv.loso(eq_lab, BET, "equity_mc", cv.ridge, regress=True),
            cv.loso(eq_lab, BET + TIMING_FEATURES, "equity_mc", cv.ridge, regress=True)),
    }

    # betting baseline within vs across sessions (replaces the earlier preprint's "0.75")
    R["r1"]["betting_transfer"] = {
        "all_labeled_within": auc_block(cv.within(lab1, BET, T)),
        "all_labeled_loso": auc_block(cv.loso(lab1, BET, T)),
    }

    # ---- identity-hygiene arc (two sessions)
    arc = []
    for name, shards in D.ARC_STAGES:
        d = D.covered(D.load_round(features, D.ARC_SESSIONS, shards), T)
        blk = delta_block(cv.loso(d, BET, T), cv.loso(d, BET + FP, T))
        blk["stage"] = name
        arc.append(blk)
    R["arc"] = arc

    # ---- round 2 (all eight sessions)
    R["r2"] = {"n_covered": int(len(cov8))}
    y8, s8, h8 = cov8[T].to_numpy(float), cov8.session_id.to_numpy(), cov8.hand_id.to_numpy()
    w8 = cv.within(cov8, FP, T)
    R["r2"]["within_exact"] = auc_block(w8)
    null = perm_null(lambda yp: _pooled_and_strat(cv.within(cov8, FP, T, y=yp)),
                     y8, s8, h8, max(n_perm // 2, 200), 303, n_jobs)
    R["r2"]["within_exact_perm"] = null_report(_pooled_and_strat(w8), null)
    p_, s_, vals = seed_avg_within(cov8, FP, seeds)
    R["r2"]["within_seeds"] = {"pooled_mean": p_, "stratified_mean": s_,
                               "pooled_range": [min(v[0] for v in vals), max(v[0] for v in vals)],
                               "stratified_range": [min(v[1] for v in vals),
                                                    max(v[1] for v in vals)]}
    null = perm_null(lambda yp: seed_avg_within(cov8, FP, seeds, y=yp)[:2],
                     y8, s8, h8, n_perm_within, 404, n_jobs)
    R["r2"]["within_seeds_perm"] = null_report((p_, s_), null)
    zero = cov8.assign(_c=0.0)
    R["r2"]["intercept_within_exact"] = _pooled_and_strat(cv.within(zero, ["_c"], T))[0]
    R["r2"]["intercept_within_seeds"] = seed_avg_within(zero, ["_c"], seeds)[0]
    R["r2"]["intercept_loso"] = _pooled_and_strat(cv.loso(zero, ["_c"], T))[0]
    beh8 = cv.loso(cov8, FP, T)
    R["r2"]["beh_only_loso"] = auc_block(beh8)
    null = perm_null(lambda yp: _pooled_and_strat(cv.loso(cov8, FP, T, y=yp)),
                     y8, s8, h8, n_perm, 505, n_jobs)
    R["r2"]["beh_only_loso_perm"] = null_report(_pooled_and_strat(beh8), null)
    R["r2"]["face_pose_delta"] = delta_block(cv.loso(cov8, BET, T), cv.loso(cov8, BET + FP, T))

    # ---- DINOv2 probe (round 2 experiment A, the four round 1 sessions).
    # The window embeddings are face representations and are not in the
    # public release, so this block is skipped when they are absent.
    if not all((features / f"{s}.embeddings.csv").exists() for s in D.ROUND1):
        R["dino"] = None
        return R
    demb, ecols = D.with_embeddings(features, cov1, D.ROUND1)
    R["dino"] = {"n": int(len(demb))}
    R["dino"]["delta"] = delta_block(
        cv.loso(demb, BET, T),
        cv.loso(demb, ecols + BET, T, cv.embedding_probe(ecols, BET)))
    probe = cv.embedding_probe(ecols, [])
    pl = cv.loso(demb, ecols, T, probe)
    R["dino"]["probe_loso"] = auc_block(pl)
    pw = cv.within(demb, ecols, T, probe)
    R["dino"]["probe_within"] = auc_block(pw)
    yd, sd_, hd = demb[T].to_numpy(float), demb.session_id.to_numpy(), demb.hand_id.to_numpy()
    null = perm_null(lambda yp: _pooled_and_strat(cv.within(demb, ecols, T, probe, y=yp)),
                     yd, sd_, hd, max(n_perm_within // 2, 100), 606, n_jobs)
    R["dino"]["probe_within_perm"] = null_report(_pooled_and_strat(pw), null)
    null = perm_null(lambda yp: _pooled_and_strat(cv.loso(demb, ecols, T, probe, y=yp)),
                     yd, sd_, hd, max(n_perm_within // 2, 100), 707, n_jobs)
    R["dino"]["probe_loso_perm"] = null_report(_pooled_and_strat(pl), null)
    # Preregistered secondary (round 2, experiment A.3): delta Spearman rho
    # for continuous equity, betting + probe over betting, out of session.
    deq = demb[demb.equity_mc.notna()]
    R["dino"]["continuous"] = spearman_block(
        cv.loso(deq, BET, "equity_mc", cv.ridge, regress=True),
        cv.loso(deq, ecols + BET, "equity_mc", cv.embedding_probe(ecols, BET, regress=True),
                regress=True))
    return R


# ----------------------------------------------------------------- outputs


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def write_json(R: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(R), indent=1, sort_keys=False) + "\n")


def _f(x, d=3):
    return f"{x:.{d}f}"


def _s(x, d=3):
    v = round(x, d)
    if v == 0:
        v = 0.0
    return f"{v:+.{d}f}"


def _ci(lo_hi, signed=True, d=3):
    fmt = _s if signed else _f
    return f"[{fmt(lo_hi[0], d)}, {fmt(lo_hi[1], d)}]"


def _int(n):
    return f"{n:,}".replace(",", "{,}")


def _p(p):
    """Relation and value, used as $p\\N...$ in the manuscript."""
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def macros(R: dict) -> list[tuple[str, str]]:
    """LaTeX macro name -> value. Values are math-mode safe (use inside $...$)."""
    m: list[tuple[str, str]] = []

    def add(name, val):
        m.append((name, val))

    def delta(prefix, b, strat=True):
        add(prefix + "Delta", _s(b["delta"]))
        add(prefix + "CI", _ci(b["delta_ci"]))
        add(prefix + "N", _int(b["n"]))
        if strat:
            add(prefix + "SDelta", _s(b["delta_strat"]))
            add(prefix + "SCI", _ci(b["delta_strat_ci"]))

    def aucb(prefix, b):
        add(prefix + "Auc", _f(b["pooled"]))
        add(prefix + "AucCI", _ci(b["pooled_ci"], signed=False))
        add(prefix + "SAuc", _f(b["stratified"]))
        add(prefix + "SAucCI", _ci(b["stratified_ci"], signed=False))
        add(prefix + "N", _int(b["n"]))
        per = [v["auc"] for v in b["per_session"].values() if not np.isnan(v["auc"])]
        add(prefix + "Min", _f(min(per), 2))
        add(prefix + "Max", _f(max(per), 2))

    def perm(prefix, pr):
        for kind, tag in [("pooled", ""), ("stratified", "S")]:
            q = pr[kind]
            add(prefix + tag + "NullMean", _f(q["null_mean"]))
            add(prefix + tag + "NullSD", _f(q["null_sd"]))
            add(prefix + tag + "NullLo", _f(q["null_lo"]))
            add(prefix + tag + "NullHi", _f(q["null_hi"]))
            add(prefix + tag + "PLow", _p(q["p_lower"]))
            add(prefix + tag + "PUp", _p(q["p_upper"]))
            add(prefix + tag + "PTwo", _p(q["p_two_sided"]))
            add(prefix + tag + "NPerm", _int(q["n_perm"]))

    ds = R["dataset"]["sessions"]
    for k in ["hours", "snapshots", "hands", "decisions", "labeled", "covered"]:
        tot = sum(r[k] for r in ds)
        add("Tot" + k.capitalize(), _f(tot, 1) if k == "hours" else _int(tot))
    fc = [r["primary_face_coverage"] for r in ds]
    add("FaceCovMin", f"{100 * min(fc):.0f}")
    add("FaceCovMax", f"{100 * max(fc):.0f}")
    br = [r["covered_base_rate"] for r in ds]
    add("BaseRateMin", f"{100 * min(br):.0f}")
    add("BaseRateMax", f"{100 * max(br):.0f}")
    pos = [r["covered_pos"] for r in ds]
    add("PosMin", str(min(pos)))
    add("PosMax", str(max(pos)))
    add("PrimaryShare", f"{100 * R['dataset']['primary_share_covered']:.0f}")
    add("PrimaryCovered", _int(R["dataset"]["primary_covered"]))

    r1 = R["r1"]
    add("RoneN", _int(r1["n_covered"]))
    add("RonePrimaryN", _int(r1["primary_covered"]))
    add("RoneLabeled", _int(r1["n_labeled"]))
    p = r1["primary"]
    delta("Prim", p)
    add("PrimBase", _f(p["auc_base"]))
    add("PrimSBase", _f(p["strat_base"]))
    add("PrimLL", _s(p["delta_logloss"]))
    add("PrimLLCI", _ci(p["delta_logloss_ci"]))
    add("PrimBrier", _s(p["delta_brier"], 4))
    add("PrimBrierCI", _ci(p["delta_brier_ci"], d=4))
    sm = p["session_mean_delta"]
    add("PrimSessMean", _s(sm["mean"]))
    add("PrimSessCI", _ci((sm["lo"], sm["hi"])))
    neg = sum(v < 0 for v in p["per_session_delta"].values())
    add("PrimSessNeg", str(neg))
    n_sess = len(p["per_session_delta"])
    add("PrimSignP", f"{binomtest(neg, n_sess, 0.5).pvalue:.3f}")
    dev = [r["covered"] for r in ds if r["session_id"] in D.ARC_SESSIONS]
    new_r1 = [r["session_id"] for r in ds
              if r["round"] == 1 and r["session_id"] not in D.ARC_SESSIONS]
    add("PrimDevN", _int(sum(dev)))
    add("PrimNewN", _int(sum(r["covered"] for r in ds if r["session_id"] in new_r1)))
    add("PrimNewNeg", str(sum(p["per_session_delta"][s_] < 0 for s_ in new_r1)))
    aucb("BehOne", r1["beh_only_loso"])
    perm("BehOne", r1["beh_only_loso_perm"])
    add("BehOneIntercept", _f(r1["intercept_loso"]))
    add("BehOnePSZ", _f(r1["beh_only_player_session_z"]["pooled"]))
    for key, pre in [("l2_c0.1", "ArmLtwoA"), ("l2_c0.01", "ArmLtwoB"), ("l1_c0.5", "ArmLoneA"),
                     ("l1_c0.1", "ArmLoneB"), ("l1_c0.05", "ArmLoneC"), ("player_session_z", "ArmPSZ"),
                     ("within_person", "ArmPerson"), ("events_only", "ArmEvents"),
                     ("all_behavior", "ArmAll")]:
        delta(pre, r1["arms"][key])
    add("ArmLoneBBase", _f(r1["arms"]["l1_c0.1"]["auc_base"]))
    add("ArmLoneBSBase", _f(r1["arms"]["l1_c0.1"]["strat_base"]))
    add("ArmLtwoBBase", _f(r1["arms"]["l2_c0.01"]["auc_base"]))
    for key, pre in [("l2_c0.01", "VoneLtwoB"), ("l1_c0.1", "VoneLoneB"), ("l1_c0.05", "VoneLoneC")]:
        add(pre, _s(r1["arms_v1_style"][key]))
    aucb("WOne", r1["within_exact"])
    add("WOneSeedMean", _f(r1["within_seeds"]["pooled_mean"]))
    sg = r1["signs"]
    add("SignConsistent", str(sg["n_consistent"]))
    add("SignNullPZero", f"{sg['null_p_zero_consistent']:.2f}")
    add("SignAnalyticPZero", f"{sg['analytic_p_zero_consistent']:.2f}")
    add("SignNullMean", f"{sg['null_mean_consistent']:.1f}")
    add("SignLRT", f"{sg['lrt']['lr']:.1f}")
    add("SignLRTdf", str(sg["lrt"]["df"]))
    add("SignLRTp", f"{sg['lrt']['p']:.2f}")
    add("SignLRTpPerm", f"{sg['lrt']['p_perm']:.2f}")
    add("SignLRTNullMean", f"{sg['lrt']['null_mean']:.1f}")
    for tgt, pre in [("is_weak", "TimeW"), ("is_bluff", "TimeB")]:
        delta(pre, r1["timing"][tgt])
    add("TimeWHi", _s(r1["timing"]["is_weak"]["delta_ci"][1]))
    add("NSeeds", str(R["config"]["n_seeds"]))
    r1pos = [r["covered_pos"] for r in ds if r["round"] == 1]
    add("RonePosMin", str(min(r1pos)))
    add("RonePosMax", str(max(r1pos)))
    c = r1["continuous"]
    for key, pre in [("face_pose", "RhoFP"), ("timing", "RhoTime")]:
        add(pre + "Delta", _s(c[key]["delta"]))
        add(pre + "CI", _ci(c[key]["delta_ci"]))
        add(pre + "WDelta", _s(c[key]["delta_within"]))
        add(pre + "WCI", _ci(c[key]["delta_within_ci"]))
        add(pre + "N", _int(c[key]["n"]))
    bt = r1["betting_transfer"]
    add("BetWithin", _f(bt["all_labeled_within"]["pooled"]))
    add("BetLoso", _f(bt["all_labeled_loso"]["pooled"]))
    add("BetSWithin", _f(bt["all_labeled_within"]["stratified"]))
    add("BetSLoso", _f(bt["all_labeled_loso"]["stratified"]))

    for blk, pre in zip(R["arc"], ["ArcA", "ArcB", "ArcC"]):
        delta(pre, blk)

    r2 = R["r2"]
    add("RtwoN", _int(r2["n_covered"]))
    aucb("WEight", r2["within_exact"])
    perm("WEight", r2["within_exact_perm"])
    ws = r2["within_seeds"]
    add("WSeedMean", _f(ws["pooled_mean"]))
    add("WSeedLo", _f(ws["pooled_range"][0]))
    add("WSeedHi", _f(ws["pooled_range"][1]))
    add("WSeedSMean", _f(ws["stratified_mean"]))
    add("WSeedSLo", _f(ws["stratified_range"][0]))
    add("WSeedSHi", _f(ws["stratified_range"][1]))
    perm("WSeed", r2["within_seeds_perm"])
    add("WEightExcess", _f(r2["within_exact_perm"]["pooled"]["observed"]
                           - r2["within_exact_perm"]["pooled"]["null_mean"]))
    add("WEightSExcess", _f(r2["within_exact_perm"]["stratified"]["observed"]
                            - r2["within_exact_perm"]["stratified"]["null_mean"]))
    add("BehEightBelow", str(sum(v["auc"] < 0.5 for v in
                                 r2["beh_only_loso"]["per_session"].values())))
    ps8 = r2["beh_only_loso"]["per_session"]
    new2 = [s_.video_id for s_ in D.SESSIONS if s_.round == 2]
    w = {k: ps8[k]["n_pos"] * (ps8[k]["n"] - ps8[k]["n_pos"]) for k in new2}
    add("BehEightNewSAuc", _f(sum(w[k] * ps8[k]["auc"] for k in new2) / sum(w.values())))
    add("BehOneBelow", str(sum(v["auc"] < 0.5 for v in
                               r1["beh_only_loso"]["per_session"].values())))
    add("InterceptWithin", _f(r2["intercept_within_exact"]))
    add("InterceptWithinSeeds", _f(r2["intercept_within_seeds"]))
    add("InterceptLosoEight", _f(r2["intercept_loso"]))
    aucb("BehEight", r2["beh_only_loso"])
    perm("BehEight", r2["beh_only_loso_perm"])
    delta("FPEight", r2["face_pose_delta"])
    best = max(r2["within_exact"]["per_session"].items(), key=lambda kv: kv[1]["auc"])
    add("WEightBestSession", D.LABEL[best[0]])

    # Table I body (rows only; rules live in the manuscript)
    rows = []
    for r in ds:
        rows.append(" & ".join([r["label"], _f(r["hours"], 1), _int(r["snapshots"]),
                                _int(r["hands"]), _int(r["decisions"]), _int(r["labeled"]),
                                _int(r["covered"]), str(r["covered_pos"])]) + r" \\")
    add("DatasetRows", " ".join(rows))
    tot = ["Total", _f(sum(r["hours"] for r in ds), 1)] + [
        _int(sum(r[k] for r in ds)) for k in
        ["snapshots", "hands", "decisions", "labeled", "covered", "covered_pos"]]
    add("DatasetTotal", " & ".join(tot) + r" \\")

    # sign table body (round 1 sessions in chronological order)
    pretty = {"blink_rate": "blink rate", "smile_asymmetry": "smile asymmetry",
              "smile_mean": "smile mean", "gaze_dispersion": "gaze dispersion",
              "brow_activity": "brow activity", "wrist_peak_speed_norm": "wrist peak speed",
              "wrist_jerk_ldj": "wrist smoothness (LDJ)", "wrist_sparc": "wrist SPARC",
              "lean_std": "lean variability", "head_motion": "head motion"}
    order = [s.video_id for s in D.SESSIONS if s.round == 1]
    tab = sg["table"]
    srows = []
    for c in D.FACE_POSE:
        cells = ["$+$" if tab[o][c] > 0 else "$-$" for o in order]
        srows.append(" & ".join([pretty[c]] + cells) + r" \\")
    add("SignRows", " ".join(srows))

    dn = R["dino"]
    if dn is None:
        return m
    delta("Dino", dn["delta"])
    aucb("DinoProbe", dn["probe_loso"])
    aucb("DinoWithin", dn["probe_within"])
    perm("DinoWithin", dn["probe_within_perm"])
    perm("DinoProbe", dn["probe_loso_perm"])
    add("DinoProbeExcess", _f(dn["probe_loso_perm"]["pooled"]["observed"]
                              - dn["probe_loso_perm"]["pooled"]["null_mean"]))
    add("DinoRhoDelta", _s(dn["continuous"]["delta"]))
    add("DinoRhoCI", _ci(dn["continuous"]["delta_ci"]))
    add("DinoRhoN", _int(dn["continuous"]["n"]))
    add("DinoBase", _f(dn["delta"]["auc_base"]))
    return m


def write_macros(R: dict, path: Path) -> None:
    lines = ["% Generated by `pokertell paper-numbers`; do not edit by hand."]
    seen = set()
    for name, val in macros(R):
        assert name.isalpha(), name
        assert name not in seen, f"duplicate macro {name}"
        seen.add(name)
        lines.append(f"\\newcommand{{\\N{name}}}{{{val}}}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
