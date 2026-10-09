"""
TrustX-SDN — shared configuration, data preparation and model definitions.

Imported by all three notebooks so that the data preparation is defined once
and is identical everywhere.

    from trustx_common import *
    X_search, y_search, X_eval, y_eval, aside_eval, SCORED, RARE = prepare()
"""

import os
import json
import time
import warnings
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import check_is_fitted

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)


# ---------------------------------------------------------------------------
# Configuration. Every value the paper reports is set here.
# ---------------------------------------------------------------------------
CFG = dict(
    DATA_DIR="./InSDN",
    FILES=["Normal_data.csv", "OVS.csv", "metasploitable-2.csv"],
    OUT_DIR="./results",

    SEED=42,
    N_SPLITS=5,
    N_REPEATS=2,             # 5 x 2 = 10 fits per model
    RARE_MIN=20,             # classes below this are reported descriptively only

    SEARCH_FRAC=0.30,        # development partition for AutoML; remainder is evaluation

    K_FEATURES=30,           # selected inside each training fold
    BLEND_SIZE=0.25,         # holdout fraction inside each training fold

    H2O_MAX_RUNTIME=7200,    # seconds
    H2O_MAX_MODELS=40,
    H2O_MEM="16G",
    H2O_SORT_METRIC="mean_per_class_error",

    BALANCE=True,
    MINORITY_TARGET=5000,

    SUBSAMPLE=None,          # e.g. 50000 for a fast trial run; None uses all data
)

SEED = CFG["SEED"]
OUT = CFG["OUT_DIR"]
Path(OUT).mkdir(parents=True, exist_ok=True)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Base learners returned by the AutoML search (see 1_automl_search.ipynb).
# Hard-coded here so the evaluation can be reproduced without rerunning the
# two-hour search.
# ---------------------------------------------------------------------------
def make_base():
    return [
        ("RF", RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                      random_state=SEED)),
        ("ET", ExtraTreesClassifier(n_estimators=100, n_jobs=-1,
                                    random_state=SEED)),
        ("GBM", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                               early_stopping=True,
                                               validation_fraction=0.15,
                                               n_iter_no_change=10,
                                               random_state=SEED)),
    ]


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
ID_COLS = ["Flow ID", "Src IP", "Source IP", "Dst IP", "Destination IP",
           "Src Port", "Source Port", "Dst Port", "Destination Port",
           "Timestamp", "Unnamed: 0", "__source__"]


def load_and_align(data_dir=None, files=None, verbose=True):
    """Concatenate the InSDN capture files on the intersection of their columns.

    Columns present in only some files are dropped: a column missing from one
    capture is NaN for every row of that capture, which encodes the source file
    and therefore acts as a proxy for the class label.
    """
    data_dir = data_dir or CFG["DATA_DIR"]
    files = files or CFG["FILES"]

    frames = OrderedDict()
    for f in files:
        df = pd.read_csv(os.path.join(data_dir, f), low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        frames[f] = df
        if verbose:
            print(f"  {f:28s} rows={len(df):>9,}  cols={df.shape[1]:>3}")

    colsets = {n: set(d.columns) for n, d in frames.items()}
    common = set.intersection(*colsets.values())
    union = set().union(*colsets.values())

    if verbose:
        print(f"\n  columns in all files : {len(common)}")
        print(f"  columns dropped      : {len(union - common)}")
        for c in sorted(union - common):
            print(f"      {c!r} present only in "
                  f"{[n for n in frames if c in colsets[n]]}")

    ordered = [c for c in frames[files[0]].columns if c in common]
    out = pd.concat([d[ordered].assign(__source__=n) for n, d in frames.items()],
                    ignore_index=True)
    if verbose:
        print(f"\n  combined: {out.shape[0]:,} rows x {out.shape[1]-1} cols")
    return out, sorted(union - common)


def duplicate_table(X, y):
    """Per-class count of exact duplicate feature vectors."""
    dup = X.duplicated(keep="first")
    rows = []
    for lab in pd.unique(y):
        m = (y == lab)
        tot, d = int(m.sum()), int(dup[m].sum())
        rows.append(dict(Class=lab, Total=tot, Duplicates=d,
                         Pct=100 * d / max(tot, 1), Unique=tot - d))
    tab = pd.DataFrame(rows).sort_values("Total", ascending=False)
    tab.loc["TOTAL"] = dict(Class="TOTAL", Total=len(X),
                            Duplicates=int(dup.sum()),
                            Pct=100 * dup.mean(),
                            Unique=int((~dup).sum()))
    return tab, dup


def prepare(verbose=True, dedup=True):
    """Load, clean, deduplicate and partition InSDN.

    None of these steps estimates a parameter from the data, so all of them run
    before the split. Imputation, scaling, selection and resampling are fitted
    inside training folds only; see build_pipeline().

    Returns
    -------
    X_search, y_search : development partition, used for the AutoML search only
    X_eval,  y_eval    : evaluation partition, carries the reported results
    aside_eval         : Timestamp and source IP, kept for alternative splits
    SCORED, RARE       : class names above and below RARE_MIN
    dup_tab            : per-class duplicate counts
    """
    raw, _ = load_and_align(verbose=verbose)

    # label hygiene
    label_col = "Label" if "Label" in raw.columns else raw.columns[-2]
    raw[label_col] = raw[label_col].astype(str).str.strip()
    raw["y"] = raw[label_col].map(
        {v: v.strip().upper().replace("_", "-").replace(" ", "-")
         for v in raw[label_col].unique()})

    # columns kept aside for the temporal and host-based splits
    aside = pd.DataFrame(index=raw.index)
    for c in ["Timestamp", "Src IP", "Source IP"]:
        if c in raw.columns:
            aside[c] = raw[c]

    drop = ID_COLS + [label_col, "y"]
    feat_cols = [c for c in raw.columns
                 if c not in drop and pd.api.types.is_numeric_dtype(raw[c])]

    X = raw[feat_cols].replace([np.inf, -np.inf], np.nan)
    y = raw["y"].to_numpy(dtype=object)

    # constant columns carry no signal and inflate the reported feature count
    nuniq = X.nunique(dropna=False)
    const = nuniq[nuniq <= 1].index.tolist()
    if const:
        X = X.drop(columns=const)
    if verbose:
        print(f"\nnumeric behavioural features: {X.shape[1]} "
              f"({len(const)} constant columns removed)")

    dup_tab, dup_mask = duplicate_table(X, y)
    if verbose:
        print("\nduplicate feature vectors by class:")
        print(dup_tab.to_string(index=False,
                                float_format=lambda v: f"{v:.2f}"))
    dup_tab.to_csv(f"{OUT}/table_duplicates.csv", index=False)

    if dedup:
        keep = ~dup_mask.values
        X = X.loc[keep].reset_index(drop=True)
        y = y[keep]
        aside = aside.loc[keep].reset_index(drop=True)
        if verbose:
            print(f"\nafter deduplication: {len(X):,} rows")

    if CFG["SUBSAMPLE"]:
        idx, _ = train_test_split(np.arange(len(X)),
                                  train_size=min(CFG["SUBSAMPLE"], len(X)),
                                  stratify=y, random_state=SEED)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
        aside = aside.iloc[idx].reset_index(drop=True)
        print(f"*** subsampled to {len(X):,} rows (trial run only) ***")

    # development / evaluation partition
    i_search, i_eval = train_test_split(np.arange(len(X)),
                                        train_size=CFG["SEARCH_FRAC"],
                                        stratify=y, random_state=SEED)
    X_search = X.iloc[i_search].reset_index(drop=True).astype("float64")
    X_eval = X.iloc[i_eval].reset_index(drop=True).astype("float64")
    y_search = np.asarray(y[i_search], dtype=object)
    y_eval = np.asarray(y[i_eval], dtype=object)
    aside_eval = aside.iloc[i_eval].reset_index(drop=True)

    # classes too small to oversample, stratify or score stably
    vc = pd.Series(y_eval).value_counts()
    RARE = sorted(vc[vc < CFG["RARE_MIN"]].index.tolist())
    SCORED = sorted(vc[vc >= CFG["RARE_MIN"]].index.tolist())
    if RARE:
        keep = ~pd.Series(y_eval).isin(RARE).values
        X_eval = X_eval.loc[keep].reset_index(drop=True)
        y_eval = y_eval[keep]
        aside_eval = aside_eval.loc[keep].reset_index(drop=True)

    if verbose:
        print(f"\ndevelopment partition : {len(X_search):>8,} rows (AutoML only)")
        print(f"evaluation partition  : {len(X_eval):>8,} rows (reported results)")
        print(f"scored classes ({len(SCORED)}): {SCORED}")
        if RARE:
            print(f"excluded, too few instances: "
                  f"{[(c, int(vc[c])) for c in RARE]}")

    return X_search, y_search, X_eval, y_eval, aside_eval, SCORED, RARE, dup_tab


# ---------------------------------------------------------------------------
# Blending ensemble
# ---------------------------------------------------------------------------
class BlendingClassifier(BaseEstimator, ClassifierMixin):
    """Blending ensemble with a strict internal holdout.

    Base learners are fitted on a fraction of the training data; their
    predicted probabilities on the disjoint remainder form the meta-features
    on which the meta-learner is fitted. No sample contributes to both, which
    is what distinguishes blending from stacking.
    """

    def __init__(self, estimators=None, meta_learner=None, blend_size=0.25,
                 random_state=42, passthrough=False):
        self.estimators = estimators
        self.meta_learner = meta_learner
        self.blend_size = blend_size
        self.random_state = random_state
        self.passthrough = passthrough

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        try:
            Xb, Xh, yb, yh = train_test_split(
                X, y, test_size=self.blend_size,
                random_state=self.random_state, stratify=y)
        except ValueError:
            Xb, Xh, yb, yh = train_test_split(
                X, y, test_size=self.blend_size, random_state=self.random_state)

        meta = [self._aligned_proba(clone(est).fit(Xb, yb), Xh)
                for _, est in self.estimators]
        M = np.hstack(meta)
        if self.passthrough:
            M = np.hstack([M, Xh])
        self.meta_ = clone(self.meta_learner).fit(M, yh)

        # refit the bases on all the training data; the meta weights stay as learned
        self.deploy_base_ = [(n, clone(e).fit(X, y)) for n, e in self.estimators]
        return self

    def _aligned_proba(self, est, X):
        P = est.predict_proba(X)
        out = np.zeros((X.shape[0], len(self.classes_)))
        pos = {c: i for i, c in enumerate(self.classes_)}
        for j, c in enumerate(est.classes_):
            out[:, pos[c]] = P[:, j]
        return out

    def _meta_features(self, X):
        M = np.hstack([self._aligned_proba(e, X) for _, e in self.deploy_base_])
        return np.hstack([M, X]) if self.passthrough else M

    def predict(self, X):
        check_is_fitted(self, "meta_")
        return self.meta_.predict(self._meta_features(np.asarray(X)))

    def predict_proba(self, X):
        check_is_fitted(self, "meta_")
        return self.meta_.predict_proba(self._meta_features(np.asarray(X)))

    @property
    def blend_weights_(self):
        """Normalised weight per base learner, from the meta-learner coefficients."""
        check_is_fitted(self, "meta_")
        C = np.abs(self.meta_.coef_).sum(axis=0)
        k = len(self.classes_)
        w = np.array([C[i * k:(i + 1) * k].sum()
                      for i in range(len(self.deploy_base_))])
        return dict(zip([n for n, _ in self.deploy_base_], w / w.sum()))


# ---------------------------------------------------------------------------
# Leakage-free pipeline
# ---------------------------------------------------------------------------
def _strategy(y):
    """Lift minority classes toward MINORITY_TARGET, skipping those too small."""
    vc = pd.Series(y).value_counts()
    target = CFG["MINORITY_TARGET"]
    return {c: min(target, max(int(n), int(n * 2)))
            for c, n in vc.items() if n < target and n >= 6}


class SafeSMOTE(SMOTE):
    """SMOTE that recomputes k_neighbors from each fold's own class counts.

    The default k_neighbors=5 fails whenever a training fold contains a class
    with fewer than six members.
    """

    def _fit_resample(self, X, y, **params):
        vc = pd.Series(y).value_counts()
        eligible = vc[vc >= 6]
        if eligible.empty:
            return X, y
        self.n_neighbors = self.k_neighbors = max(1, min(5, int(eligible.min()) - 1))
        return super()._fit_resample(X, y, **params)


def build_pipeline(model, k_features=None, balance=None, seed=None):
    """Every step that fits a parameter lives inside the pipeline.

    cross_validate therefore refits each step on every training fold and only
    transforms the test fold. imblearn's Pipeline is required rather than
    scikit-learn's: it skips the resampling step at predict time, so the test
    fold is never resampled.
    """
    k_features = k_features or CFG["K_FEATURES"]
    balance = CFG["BALANCE"] if balance is None else balance
    seed = seed or SEED

    steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
        ("select", SelectKBest(mutual_info_classif, k=k_features)),
    ]
    if balance:
        steps.append(("balance", SafeSMOTE(sampling_strategy=_strategy,
                                           k_neighbors=5, random_state=seed)))
    steps.append(("clf", model))
    return ImbPipeline(steps)


def make_models():
    """The three base learners plus the blender built from them."""
    base = make_base()
    blender = BlendingClassifier(estimators=base,
                                 meta_learner=LogisticRegression(max_iter=3000),
                                 blend_size=CFG["BLEND_SIZE"],
                                 random_state=SEED)
    models = OrderedDict([(n, clone(e)) for n, e in base])
    models["Blender"] = blender
    return base, models


def transform_only(pipe, X):
    """Apply every fitted transformer, skipping samplers.

    pipe[:-1].transform() does not work on an imblearn pipeline, because the
    SMOTE step has no transform method.
    """
    Xt = X
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "transform"):
            Xt = step.transform(Xt)
    return np.asarray(Xt)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def mean_ci(s, conf=0.95):
    """Mean and half-width of the confidence interval."""
    s = np.asarray(s, float)
    n = len(s)
    if n < 2:
        return float(s.mean()), 0.0
    h = stats.t.ppf((1 + conf) / 2, n - 1) * s.std(ddof=1) / np.sqrt(n)
    return float(s.mean()), float(h)


def corrected_ttest(a, b, n_splits, n_repeats):
    """Nadeau-Bengio corrected paired t-test for repeated k-fold CV.

    The naive paired t-test over CV folds is anti-conservative, because folds
    share training data and the variance of the difference is underestimated.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0, float(d.mean())
    test_ratio = 1.0 / n_splits
    corr = var * (1.0 / n + test_ratio / (1.0 - test_ratio))
    t = d.mean() / np.sqrt(corr)
    return float(t), float(2 * (1 - stats.t.cdf(abs(t), df=n - 1))), float(d.mean())


def cohens_d(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else 0.0


def mcnemar(y_true, pa, pb):
    """McNemar's test on two sets of pooled out-of-fold predictions."""
    ok_a, ok_b = (pa == y_true), (pb == y_true)
    n01, n10 = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    n = n01 + n10
    if n == 0:
        return dict(n01=0, n10=0, stat=0.0, p=1.0, method="identical")
    if n < 25:
        return dict(n01=n01, n10=n10, stat=float(min(n01, n10)),
                    p=float(stats.binomtest(n01, n, 0.5).pvalue),
                    method="exact binomial")
    chi2 = (abs(n01 - n10) - 1.0) ** 2 / n
    return dict(n01=n01, n10=n10, stat=float(chi2),
                p=float(1 - stats.chi2.cdf(chi2, 1)),
                method="chi2 (corrected)")
