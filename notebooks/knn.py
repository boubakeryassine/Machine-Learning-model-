import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
)

ALERT_BUDGET = 0.10
SEED = 42

PROFILE_NUM = ["num_of_prev_attempts", "studied_credits", "date_registration"]
ORDINAL_CATS = {
    "age_band": ["0-35", "35-55", "55<=", "missing"],
    "imd_band": [
        "0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
        "50-60%", "60-70%", "70-80%", "80-90%", "90-100%", "Unknown", "missing",
    ],
    "highest_education": [
        "No Formal quals", "Lower Than A Level", "A Level or Equivalent",
        "HE Qualification", "Post Graduate Qualification", "missing",
    ],
}
NOMINAL_CAT = ["code_module", "gender", "region", "disability"]
PROFILE_CAT = list(ORDINAL_CATS.keys()) + NOMINAL_CAT

ACTIVITY_NUM = [
    "log_total_clicks",
    "active_days",
    "n_resources",
    "clicks_last_7d",
    "days_since_last_activity",
    "has_vle_activity",
    "n_submitted",
    "n_late",
    "n_missing_due",
    "mean_days_early",
]
SKEWED_COLS = ["active_days", "n_resources", "clicks_last_7d"]


def log1p_cols(df):
    out = df.copy()
    for c in SKEWED_COLS:
        if c in out.columns:
            out[c] = np.log1p(np.clip(out[c].astype(float), a_min=0.0, a_max=None))
    return out


def scale_block(arr, weight=1.0):
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    return np.asarray(arr, dtype=float) * weight


FEATURE_SETS = {
    "Profile only": PROFILE_NUM + PROFILE_CAT,
    "Profile + activity + submissions": PROFILE_NUM + ACTIVITY_NUM + PROFILE_CAT,
}

ALL_COLS = list(dict.fromkeys(PROFILE_NUM + ACTIVITY_NUM + PROFILE_CAT))
X = table[ALL_COLS].copy()
y = table["at_risk"].to_numpy()
groups = table["id_student"].to_numpy()

splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
tr_idx, te_idx = next(splitter.split(X, y, groups))
X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
y_tr, y_te = y[tr_idx], y[te_idx]
g_tr = groups[tr_idx]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def build_knn_preprocessor(num_cols, ord_cols, nom_cols):
    transformers = []
    if len(num_cols) > 0:
        transformers.append((
            "num",
            Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", StandardScaler()),
            ]),
            num_cols,
        ))
    if len(ord_cols) > 0:
        categories = [ORDINAL_CATS[c] for c in ord_cols]
        transformers.append((
            "ord",
            Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                ("enc", OrdinalEncoder(
                    categories=categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )),
                ("sc", StandardScaler()),
            ]),
            ord_cols,
        ))
    if len(nom_cols) > 0:
        transformers.append((
            "nom",
            Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                ("oh", OneHotEncoder(handle_unknown="ignore")),
                ("w", FunctionTransformer(scale_block, kw_args={"weight": 1.0})),
            ]),
            nom_cols,
        ))
    return ColumnTransformer(transformers)


def flag_top_k_with_ties(scores, budget=ALERT_BUDGET, seed=SEED):
    n = len(scores)
    k = int(np.ceil(budget * n))
    flags = np.zeros(n, dtype=int)
    if k <= 0:
        return flags, 0
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), -scores))
    cutoff_score = scores[order[k - 1]]
    ties_at_cutoff = int(np.sum(np.isclose(scores, cutoff_score)))
    flags[order[:k]] = 1
    return flags, ties_at_cutoff


knn_grid = {
    "model__n_neighbors": [15, 31, 51, 81, 121, 201, 301],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2],
    "pre__nom__w__kw_args": [{"weight": 0.25}, {"weight": 0.5}, {"weight": 1.0}],
}

knn_rows = []
fig, ax = plt.subplots(figsize=(6.5, 5))

for fs_name, cols in FEATURE_SETS.items():
    num_cols = [c for c in cols if c in (PROFILE_NUM + ACTIVITY_NUM)]
    ord_cols = [c for c in cols if c in ORDINAL_CATS]
    nom_cols = [c for c in cols if c in NOMINAL_CAT]

    pipe = Pipeline([
        ("log1p", FunctionTransformer(log1p_cols)),
        ("pre", build_knn_preprocessor(num_cols, ord_cols, nom_cols)),
        ("model", KNeighborsClassifier(n_jobs=None)),
    ])

    gs = GridSearchCV(
        pipe,
        param_grid=knn_grid,
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_tr[cols], y_tr, groups=g_tr)

    pos_idx = list(gs.best_estimator_.classes_).index(1)
    scores = gs.best_estimator_.predict_proba(X_te[cols])[:, pos_idx]
    preds, ties_at_cutoff = flag_top_k_with_ties(scores, budget=ALERT_BUDGET, seed=SEED)

    tn, fp, fn, tp = confusion_matrix(y_te, preds, labels=[0, 1]).ravel()
    test_ap = average_precision_score(y_te, scores)
    prec_k = precision_score(y_te, preds, zero_division=0)
    rec_k = recall_score(y_te, preds, zero_division=0)

    knn_rows.append({
        "model": "KNN",
        "features": fs_name,
        "best_params": gs.best_params_,
        "CV_AP": round(gs.best_score_, 4),
        "test_AP": round(test_ap, 4),
        f"precision@{int(ALERT_BUDGET*100)}%": round(prec_k, 4),
        f"recall@{int(ALERT_BUDGET*100)}%": round(rec_k, 4),
        "ties_at_cutoff": ties_at_cutoff,
        "flagged_at_risk_TP": int(tp),
        "missed_at_risk_FN": int(fn),
        "alerts_to_passers_FP": int(fp),
        "TN": int(tn),
    })

    p_curve, r_curve, _ = precision_recall_curve(y_te, scores)
    ax.plot(r_curve, p_curve, label=f"{fs_name} (AP={test_ap:.3f})")
    ax.scatter(rec_k, prec_k, zorder=5)

baseline_rate = y_te.mean()
ax.axhline(baseline_rate, ls=":", c="grey", label=f"No-skill baseline ({baseline_rate:.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("KNN — Precision-Recall Curve (Test Set)")
ax.legend(loc="best")
plt.tight_layout()
plt.show()

knn_results = pd.DataFrame(knn_rows)
print("\n=== KNN RESULTS ===")
print(knn_results.to_string(index=False))

k_total = int(np.ceil(ALERT_BUDGET * len(y_te)))
extra_tp_knn = int(knn_results.loc[1, "flagged_at_risk_TP"] - knn_results.loc[0, "flagged_at_risk_TP"])
print(
    f"\nKNN summary at {k_total} alerts ({int(ALERT_BUDGET*100)}% budget): "
    f"{extra_tp_knn:+d} additional future failures/withdrawals identified with activity + submission data."
)
