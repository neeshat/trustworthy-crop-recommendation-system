"""
crop_cascade_lib.py
-------------------
Core library for the Certified Sensor-Acquisition Cascade (CSAC) for crop recommendation.

A cascade has K stages. Stage k uses all sensor tiers 1..k (cheap -> expensive).
A confidence gate decides per sample whether to stop at stage k or to acquire the next tier.
Prediction sets are produced by Mondrian split-conformal prediction whose taxonomy is the
exit stage, so coverage >= 1 - alpha holds *conditionally on the exit stage* (finite sample,
distribution free, under exchangeability) and therefore also marginally.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef

KIND_NAMES = ["LightGBM", "XGBoost", "RandomForest", "ExtraTrees", "HistGB"]


# ----------------------------------------------------------------------------------------------
# Preprocessing (pure numpy output -> no feature-name warnings anywhere)
# ----------------------------------------------------------------------------------------------
class Prep:
    """Standardise numeric columns, one-hot encode categorical columns. Unknown categories -> zeros."""

    def __init__(self, num_cols, cat_cols):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)

    def fit(self, df):
        if self.num_cols:
            self.mu = df[self.num_cols].astype(float).mean().values
            sd = df[self.num_cols].astype(float).std(ddof=0).values
            self.sd = np.where(sd < 1e-9, 1.0, sd)
        self.cats = {c: sorted(df[c].astype(str).unique().tolist()) for c in self.cat_cols}
        self.out_names, self.out_src = [], []
        for c in self.num_cols:
            self.out_names.append(c)
            self.out_src.append(c)
        for c in self.cat_cols:
            for v in self.cats[c]:
                self.out_names.append(f"{c}={v}")
                self.out_src.append(c)
        return self

    def transform(self, df):
        parts = []
        if self.num_cols:
            parts.append((df[self.num_cols].astype(float).values - self.mu) / self.sd)
        for c in self.cat_cols:
            v = df[c].astype(str).values
            for cat in self.cats[c]:
                parts.append((v == cat).astype(float).reshape(-1, 1))
        return np.hstack(parts).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Classifier factory
# ----------------------------------------------------------------------------------------------
def make_baseline(name, seed=42, n_jobs=2):
    """Strong, untuned-but-sensible baselines used in the benchmark stage."""
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  VotingClassifier, StackingClassifier)
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=n_jobs)
    if name == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=n_jobs)
    if name == "HistGB":
        return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, early_stopping=False, random_state=seed)
    if name == "XGBoost":
        return make_classifier(1, 150, 6, 0.1, 0.9, seed, n_jobs)
    if name == "LightGBM":
        return make_classifier(0, 150, 6, 0.1, 0.9, seed, n_jobs)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=150, depth=6, learning_rate=0.1, random_seed=seed, verbose=0,
                                  thread_count=n_jobs, allow_writing_files=False)
    if name == "SVM_RBF":
        return SVC(C=10.0, gamma="scale", probability=True, random_state=seed)
    if name == "kNN":
        return KNeighborsClassifier(n_neighbors=7, weights="distance")
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=seed)
    if name == "LogReg":
        return LogisticRegression(C=10.0, max_iter=1000)
    if name == "GaussianNB":
        return GaussianNB()
    if name == "SoftVoting":
        return VotingClassifier([("rf", make_baseline("RandomForest", seed, n_jobs)),
                                 ("xgb", make_classifier(1, 150, 6, 0.1, 0.9, seed, n_jobs)),
                                 ("lgb", make_classifier(0, 150, 6, 0.1, 0.9, seed, n_jobs)),
                                 ("et", make_baseline("ExtraTrees", seed, n_jobs))], voting="soft")
    if name == "Stacking":
        return StackingClassifier([("rf", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=n_jobs)),
                                   ("xgb", make_classifier(1, 100, 5, 0.1, 0.9, seed, n_jobs)),
                                   ("lgb", make_classifier(0, 100, 5, 0.1, 0.9, seed, n_jobs))],
                                  final_estimator=LogisticRegression(max_iter=500), cv=3, n_jobs=1)
    raise ValueError(name)


def make_classifier(kind, n_est=100, depth=6, lr=0.1, subsample=0.8, seed=42, n_jobs=2):
    if isinstance(kind, str):
        return make_baseline(kind, seed, n_jobs)
    kind = int(kind)
    if kind == 0:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=int(n_est), max_depth=int(depth), num_leaves=int(min(2 ** int(depth), 31)),
                              learning_rate=float(lr), subsample=float(subsample), subsample_freq=1,
                              min_child_samples=5, random_state=seed, verbose=-1, n_jobs=n_jobs)
    if kind == 1:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=int(n_est), max_depth=int(depth), learning_rate=float(lr),
                             subsample=float(subsample), tree_method="hist", random_state=seed,
                             eval_metric="mlogloss", n_jobs=n_jobs, verbosity=0)
    if kind == 2:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=int(n_est), max_depth=(None if depth >= 9 else int(depth)),
                                      random_state=seed, n_jobs=n_jobs)
    if kind == 3:
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=int(n_est), max_depth=(None if depth >= 9 else int(depth)),
                                    random_state=seed, n_jobs=n_jobs)
    if kind == 4:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=int(n_est), max_depth=int(depth), learning_rate=float(lr),
                                              early_stopping=False, random_state=seed)
    raise ValueError(f"unknown kind {kind}")


# ----------------------------------------------------------------------------------------------
# Temperature scaling (post-hoc calibration)
# ----------------------------------------------------------------------------------------------
def apply_temperature(P, T):
    z = np.log(np.clip(P, 1e-12, 1.0)) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(P, y, grid=None):
    if grid is None:
        grid = np.geomspace(0.2, 5.0, 60)
    best_T, best_nll = 1.0, np.inf
    rows = np.arange(len(y))
    for T in grid:
        Q = apply_temperature(P, T)
        nll = -np.mean(np.log(np.clip(Q[rows, y], 1e-12, 1.0)))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


# ----------------------------------------------------------------------------------------------
# One cascade stage = preprocessing + classifier (+ optional temperature scaling)
# ----------------------------------------------------------------------------------------------
class StageModel:
    def __init__(self, features, num_cols, cat_cols, n_classes, kind=0, n_est=100, depth=6, lr=0.1,
                 subsample=0.8, use_temperature=True, seed=42, n_jobs=2):
        self.features = list(features)
        self.num_cols = [c for c in features if c in set(num_cols)]
        self.cat_cols = [c for c in features if c in set(cat_cols)]
        self.n_classes = int(n_classes)
        self.kind = kind if isinstance(kind, str) else int(kind)
        self.n_est, self.depth, self.lr, self.subsample = int(n_est), int(depth), float(lr), float(subsample)
        self.use_temperature = bool(use_temperature)
        self.seed, self.n_jobs = seed, n_jobs
        self.T = 1.0

    def fit(self, X, y):
        self.prep = Prep(self.num_cols, self.cat_cols).fit(X[self.features])
        Xp = self.prep.transform(X[self.features])
        y = np.asarray(y)
        self.present = np.unique(y)
        remap = {c: i for i, c in enumerate(self.present)}
        yr = np.array([remap[v] for v in y])
        if len(self.present) < 2:
            self.clf = None
        else:
            self.clf = make_classifier(self.kind, self.n_est, self.depth, self.lr, self.subsample, self.seed, self.n_jobs)
            self.clf.fit(Xp, yr)
        return self

    def raw_proba(self, X):
        n = len(X)
        out = np.zeros((n, self.n_classes), dtype=np.float64)
        if self.clf is None:
            out[:, self.present[0]] = 1.0
            return out
        P = self.clf.predict_proba(self.prep.transform(X[self.features]))
        out[:, self.present] = P
        return out

    def fit_temperature(self, X, y):
        if self.use_temperature:
            self.T = fit_temperature(self.raw_proba(X), np.asarray(y))
        return self

    def predict_proba(self, X):
        P = self.raw_proba(X)
        if self.use_temperature and self.T != 1.0:
            P = apply_temperature(P, self.T)
        return P


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def ece_score(P, y, n_bins=15):
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(P, y, n_bins=10):
    conf = P.max(axis=1)
    acc = (P.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            rows.append((conf[m].mean(), acc[m].mean(), int(m.sum())))
    return rows


def brier_score(P, y):
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def nll_score(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0))))


# ----------------------------------------------------------------------------------------------
# Gating (routing)
# ----------------------------------------------------------------------------------------------
def confidence(P, gate="maxprob"):
    if gate == "maxprob":
        return P.max(axis=1)
    if gate == "margin":
        s = np.sort(P, axis=1)
        return s[:, -1] - s[:, -2]
    if gate == "entropy":
        H = -(P * np.log(np.clip(P, 1e-12, 1.0))).sum(axis=1) / np.log(P.shape[1])
        return 1.0 - H
    raise ValueError(gate)


def route(P_list, taus, gate="maxprob"):
    """exit stage per sample: first stage k<K-1 whose confidence >= tau_k, else the last stage."""
    K = len(P_list)
    n = P_list[0].shape[0]
    exit_stage = np.full(n, K - 1, dtype=int)
    done = np.zeros(n, dtype=bool)
    for k in range(K - 1):
        stop = (~done) & (confidence(P_list[k], gate) >= taus[k])
        exit_stage[stop] = k
        done |= stop
    return exit_stage


def pick_rows(P_list, exit_stage):
    n = len(exit_stage)
    out = np.zeros_like(P_list[0])
    for k, P in enumerate(P_list):
        m = exit_stage == k
        out[m] = P[m]
    return out


# ----------------------------------------------------------------------------------------------
# Conformal prediction (LAC and non-randomised APS scores), Mondrian by exit stage
# ----------------------------------------------------------------------------------------------
def score_matrix(P, score="lac"):
    if score == "lac":
        return 1.0 - P
    if score == "aps":
        order = np.argsort(-P, axis=1)
        sP = np.take_along_axis(P, order, axis=1)
        cs = np.cumsum(sP, axis=1)
        S = np.empty_like(P)
        np.put_along_axis(S, order, cs, axis=1)
        return S
    raise ValueError(score)


def conformal_qhat(true_scores, alpha):
    n = len(true_scores)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    if level > 1.0:
        return np.inf
    return float(np.quantile(true_scores, level, method="higher"))


def make_cat_map(expected_counts, alpha, margin=1.2):
    """Merge adjacent exit stages into Mondrian categories so every category is expected to hold >= margin/alpha
    calibration points (otherwise the conformal quantile is infinite). Depends only on routing counts."""
    n_min = int(np.ceil(margin / alpha))
    groups, cur, c = [], [], 0.0
    for k in range(len(expected_counts)):
        cur.append(k)
        c += float(expected_counts[k])
        if c >= n_min:
            groups.append(cur)
            cur, c = [], 0.0
    if cur:
        if groups:
            groups[-1].extend(cur)
        else:
            groups = [cur]
    cmap = [0] * len(expected_counts)
    for g, members in enumerate(groups):
        for k in members:
            cmap[k] = g
    return cmap


def calibrate_stages(P_cal_list, y_cal, exit_cal, alpha=0.1, score="lac", mondrian=True, cat_map=None):
    """Mondrian: one quantile per category (category = merged exit stages). Non-Mondrian: per stage from ALL calibration points.
    Returns a list with one quantile per STAGE (expanded through cat_map)."""
    K = len(P_cal_list)
    rows = np.arange(len(y_cal))
    exit_cal = np.asarray(exit_cal)
    Sall = [score_matrix(P, score)[rows, y_cal] for P in P_cal_list]
    if not mondrian:
        return [conformal_qhat(S, alpha) for S in Sall]
    if cat_map is None:
        cat_map = list(range(K))
    S = np.zeros(len(y_cal))
    for k in range(K):
        m = exit_cal == k
        S[m] = Sall[k][m]
    cat_i = np.asarray(cat_map)[exit_cal]
    qcat = {g: conformal_qhat(S[cat_i == g], alpha) for g in set(cat_map)}
    return [qcat[cat_map[k]] for k in range(K)]


def prediction_sets(P_list, exit_stage, qhat, score="lac"):
    n, C = P_list[0].shape
    sets = np.zeros((n, C), dtype=bool)
    for k, P in enumerate(P_list):
        m = exit_stage == k
        if not m.any():
            continue
        if np.isinf(qhat[k]):
            sets[m] = True
        else:
            sets[m] = score_matrix(P[m], score) <= qhat[k]
        sets[np.where(m)[0], P[m].argmax(axis=1)] = True      # never return an empty set (keeps validity)
    return sets


def route_by_setsize(P_list, qhat, score="lac", max_size=1):
    """Conformal-cascade style gate: stop at the first stage whose conformal set has <= max_size labels."""
    K = len(P_list)
    n = P_list[0].shape[0]
    exit_stage = np.full(n, K - 1, dtype=int)
    done = np.zeros(n, dtype=bool)
    for k in range(K - 1):
        if np.isinf(qhat[k]):
            continue
        S = score_matrix(P_list[k], score) <= qhat[k]
        S[np.arange(n), P_list[k].argmax(axis=1)] = True
        stop = (~done) & (S.sum(axis=1) <= max_size)
        exit_stage[stop] = k
        done |= stop
    return exit_stage


# ----------------------------------------------------------------------------------------------
# Risk-controlled gate selection (Learn-then-Test, fixed-sequence): certify P(cascade != full-sensor decision) <= eps
# ----------------------------------------------------------------------------------------------
LAMBDA_GRID = [0.9999, 0.999, 0.998, 0.995, 0.99, 0.985, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90, 0.88, 0.85,
               0.82, 0.80, 0.75, 0.70, 0.65, 0.60, 0.50, 0.40]


def ltt_select(P_list, full_pred, eps, delta, gate="maxprob", grid=None):
    """Walk a shared threshold lambda from conservative (high) to aggressive (low). H0(lambda): risk > eps, tested with the exact
    binomial test on 0/1 disagreement losses; stop at the first non-rejection (fixed-sequence testing controls the family-wise error
    at delta). Returns (lambda or None, trace). None means 'no early exit can be certified' -> always acquire every tier."""
    from scipy.stats import binom
    grid = LAMBDA_GRID if grid is None else grid
    K, n = len(P_list), len(full_pred)
    best, trace = None, []
    for lam in grid:
        ex = route(P_list, [lam] * (K - 1), gate)
        k_loss = int((pick_rows(P_list, ex).argmax(1) != full_pred).sum())
        p = float(binom.cdf(k_loss, n, eps))
        trace.append((lam, k_loss / max(n, 1), p))
        if p <= delta:
            best = lam
        else:
            break
    return best, trace


def oracle_exit(P_list, full_pred):
    """Earliest stage whose decision already equals the full-sensor decision (unattainable bound on savings)."""
    K, n = len(P_list), len(full_pred)
    ex = np.full(n, K - 1, dtype=int)
    done = np.zeros(n, bool)
    for k in range(K - 1):
        ok = (~done) & (P_list[k].argmax(1) == full_pred)
        ex[ok] = k
        done |= ok
    return ex


# ----------------------------------------------------------------------------------------------
# Evaluation of one cascade configuration on a labelled test set
# ----------------------------------------------------------------------------------------------
def cum_cost_ratio(stage_cum_cost):
    tot = float(stage_cum_cost[-1])
    return np.asarray(stage_cum_cost, dtype=float) / tot


def summarize(y, P_list, exit_stage, sets, stage_cum_cost, min_class_n=10, total_cost=None):
    n = len(y)
    P = pick_rows(P_list, exit_stage)
    pred = P.argmax(axis=1)
    ccr = np.asarray(stage_cum_cost, dtype=float) / float(total_cost if total_cost else stage_cum_cost[-1])
    cost = ccr[exit_stage]
    covered = sets[np.arange(n), y]
    size = sets.sum(axis=1)
    K = len(P_list)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "mcc": float(matthews_corrcoef(y, pred)),
        "ece": ece_score(P, y),
        "brier": brier_score(P, y),
        "nll": nll_score(P, y),
        "cost_ratio": float(cost.mean()),
        "cost_saving": float(1.0 - cost.mean()),
        "coverage": float(covered.mean()),
        "set_size": float(size.mean()),
        "singleton_rate": float((size == 1).mean()),
        "empty_or_full_rate": float((size >= P.shape[1]).mean()),
    }
    for k in range(K):
        m = exit_stage == k
        out[f"exit_frac_s{k+1}"] = float(m.mean())
        out[f"coverage_s{k+1}"] = float(covered[m].mean()) if m.any() else np.nan
        out[f"setsize_s{k+1}"] = float(size[m].mean()) if m.any() else np.nan
        out[f"acc_s{k+1}"] = float((pred[m] == y[m]).mean()) if m.any() else np.nan
    cls_cov = []
    for c in np.unique(y):
        m = y == c
        if m.sum() >= min_class_n:
            cls_cov.append(covered[m].mean())
    out["worst_class_coverage"] = float(np.min(cls_cov)) if cls_cov else np.nan
    out["mean_class_coverage"] = float(np.mean(cls_cov)) if cls_cov else np.nan
    arrays = {"y": np.asarray(y), "pred": pred, "covered": covered, "size": size, "cost": cost, "exit": exit_stage, "conf": P.max(axis=1)}
    return out, arrays


def bootstrap_ci(values, B=1000, seed=0, ci=95):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(lo), float(hi)


def bootstrap_f1_ci(y, pred, B=300, seed=0):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        vals.append(f1_score(y[i], pred[i], average="macro"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ----------------------------------------------------------------------------------------------
# Deployable cascade (used by the Streamlit app)
# ----------------------------------------------------------------------------------------------
class CascadeModel:
    """Fitted cascade. stage_models[k] uses stage_features[k] (cumulative tiers)."""

    def __init__(self, stage_models, stage_features, taus, qhat_by_alpha, classes, stage_cum_cost,
                 gate="maxprob", score="lac", alpha=0.1, feature_meta=None, tier_names=None):
        self.stage_models = stage_models
        self.stage_features = stage_features
        self.taus = list(taus)
        self.qhat_by_alpha = qhat_by_alpha          # {alpha(float): [q_1..q_K]}
        self.classes = list(classes)
        self.stage_cum_cost = list(stage_cum_cost)
        self.gate, self.score, self.alpha = gate, score, alpha
        self.feature_meta = feature_meta or {}
        self.tier_names = tier_names or [f"Tier {i+1}" for i in range(len(stage_models))]

    @property
    def K(self):
        return len(self.stage_models)

    def stage_result(self, k, row_df, alpha=None):
        """Evaluate stage k for one-row DataFrame holding at least stage_features[k]."""
        alpha = self.alpha if alpha is None else alpha
        P = self.stage_models[k].predict_proba(row_df)
        conf = float(confidence(P, self.gate)[0])
        last = (k == self.K - 1)
        stop = last or conf >= self.taus[k]
        q = self.qhat_by_alpha[alpha][k]
        if np.isinf(q):
            S = np.ones(P.shape[1], dtype=bool)
        else:
            S = (score_matrix(P, self.score) <= q)[0]
        S[int(P.argmax())] = True
        return {"stage": k, "probs": P[0], "confidence": conf, "stop": bool(stop), "set": np.where(S)[0].tolist(),
                "top1": int(P.argmax()), "cost_so_far": float(self.stage_cum_cost[k]), "full_cost": float(self.stage_cum_cost[-1]),
                "certified": bool(stop)}

    def predict_df(self, df, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        P_list = [m.predict_proba(df) for m in self.stage_models]
        ex = route(P_list, self.taus, self.gate)
        qh = self.qhat_by_alpha[alpha]
        sets = prediction_sets(P_list, ex, qh, self.score)
        return pick_rows(P_list, ex), ex, sets
