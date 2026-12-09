import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

# =====================================================================
# 1. Configuration & Feature Definitions
# =====================================================================
ALERT_BUDGET = 0.10
RANDOM_SEED = 42
TEST_RATIO = 0.20
N_CV_FOLDS = 5

PROFILE_NUMERIC = ["num_of_prev_attempts", "studied_credits", "date_registration"]
ACTIVITY_NUMERIC = [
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
SKEWED_NUMERIC = ["active_days", "n_resources", "clicks_last_7d"]

ORDINAL_LEVELS = {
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
NOMINAL_CATEGORICAL = ["code_module", "gender", "region", "disability"]
ALL_PROFILE_CATEGORICAL = list(ORDINAL_LEVELS.keys()) + NOMINAL_CATEGORICAL

EXPERIMENTS = {
    "Profile only": PROFILE_NUMERIC + ALL_PROFILE_CATEGORICAL,
    "Profile + activity + submissions": (
        PROFILE_NUMERIC + ACTIVITY_NUMERIC + ALL_PROFILE_CATEGORICAL
    ),
}

KNN_PARAM_GRID = {
    "model__n_neighbors": [15, 31, 51, 81, 121, 201, 301],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2],
    "pre__nom__w__kw_args": [{"weight": 0.25}, {"weight": 0.5}, {"weight": 1.0}],
}


# =====================================================================
# 2. Preprocessing & Evaluation Helpers
# =====================================================================
def apply_log1p_skew_fix(df):
    transformed = df.copy()
    for col in SKEWED_NUMERIC:
        if col in transformed.columns:
            clipped = np.clip(transformed[col].astype(float), a_min=0.0, a_max=None)
            transformed[col] = np.log1p(clipped)
    return transformed


def apply_block_weight(matrix, weight=1.0):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=float) * weight


def make_knn_pipeline(selected_cols):
    num_cols = [c for c in selected_cols if c in (PROFILE_NUMERIC + ACTIVITY_NUMERIC)]
    ord_cols = [c for c in selected_cols if c in ORDINAL_LEVELS]
    nom_cols = [c for c in selected_cols if c in NOMINAL_CATEGORICAL]

    blocks = []
    if num_cols:
        num_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ])
        blocks.append(("num", num_pipe, num_cols))

    if ord_cols:
        ord_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("enc", OrdinalEncoder(
                categories=[ORDINAL_LEVELS[c] for c in ord_cols],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )),
            ("sc", StandardScaler()),
        ])
        blocks.append(("ord", ord_pipe, ord_cols))

    if nom_cols:
        nom_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
            ("w", FunctionTransformer(apply_block_weight, kw_args={"weight": 1.0})),
        ])
        blocks.append(("nom", nom_pipe, nom_cols))

    return Pipeline([
        ("log1p", FunctionTransformer(apply_log1p_skew_fix)),
        ("pre", ColumnTransformer(blocks)),
        ("model", KNeighborsClassifier(n_jobs=None)),
    ])


def select_top_budget_alerts(risk_scores, budget=ALERT_BUDGET, seed=RANDOM_SEED):
    n_samples = len(risk_scores)
    n_alerts = int(np.ceil(budget * n_samples))
    alerts = np.zeros(n_samples, dtype=int)
    if n_alerts <= 0:
        return alerts, 0

    rng = np.random.default_rng(seed)
    ranked_idx = np.lexsort((rng.random(n_samples), -risk_scores))
    threshold_score = risk_scores[ranked_idx[n_alerts - 1]]
    n_ties = int(np.sum(np.isclose(risk_scores, threshold_score)))
    alerts[ranked_idx[:n_alerts]] = 1
    return alerts, n_ties


def run_knn_experiment(exp_name, cols, X_train, y_train, groups_train, X_test, y_test, cv):
    search = GridSearchCV(
        estimator=make_knn_pipeline(cols),
        param_grid=KNN_PARAM_GRID,
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train[cols], y_train, groups=groups_train)

    pos_col = list(search.best_estimator_.classes_).index(1)
    test_scores = search.best_estimator_.predict_proba(X_test[cols])[:, pos_col]
    test_alerts, cutoff_ties = select_top_budget_alerts(test_scores)

    tn, fp, fn, tp = confusion_matrix(y_test, test_alerts, labels=[0, 1]).ravel()
    test_ap = average_precision_score(y_test, test_scores)
    prec_at_budget = precision_score(y_test, test_alerts, zero_division=0)
    rec_at_budget = recall_score(y_test, test_alerts, zero_division=0)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_scores)

    summary_row = {
        "model": "KNN",
        "features": exp_name,
        "best_params": search.best_params_,
        "CV_AP": round(search.best_score_, 4),
        "test_AP": round(test_ap, 4),
        f"precision@{int(ALERT_BUDGET * 100)}%": round(prec_at_budget, 4),
        f"recall@{int(ALERT_BUDGET * 100)}%": round(rec_at_budget, 4),
        "ties_at_cutoff": cutoff_ties,
        "flagged_at_risk_TP": int(tp),
        "missed_at_risk_FN": int(fn),
        "alerts_to_passers_FP": int(fp),
        "TN": int(tn),
    }
    curve_data = (rec_curve, prec_curve, test_ap, rec_at_budget, prec_at_budget)
    return summary_row, curve_data


# =====================================================================
# 3. Student-Grouped Split & Execution
# =====================================================================
ordered_features = list(
    dict.fromkeys(PROFILE_NUMERIC + ACTIVITY_NUMERIC + ALL_PROFILE_CATEGORICAL)
)
X_all = table[ordered_features].copy()
y_all = table["at_risk"].to_numpy()
student_groups = table["id_student"].to_numpy()

group_split = GroupShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=RANDOM_SEED)
train_idx, test_idx = next(group_split.split(X_all, y_all, student_groups))

X_tr, X_te = X_all.iloc[train_idx], X_all.iloc[test_idx]
y_tr, y_te = y_all[train_idx], y_all[test_idx]
g_tr = student_groups[train_idx]

cv_splitter = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

records = []
fig, ax = plt.subplots(figsize=(6.5, 5))

for exp_label, exp_cols in EXPERIMENTS.items():
    row, (r_vals, p_vals, ap_val, rec_pt, prec_pt) = run_knn_experiment(
        exp_label, exp_cols, X_tr, y_tr, g_tr, X_te, y_te, cv_splitter
    )
    records.append(row)
    ax.plot(r_vals, p_vals, label=f"{exp_label} (AP={ap_val:.3f})")
    ax.scatter(rec_pt, prec_pt, zorder=5)

prevalence = y_te.mean()
ax.axhline(prevalence, ls=":", c="grey", label=f"No-skill baseline ({prevalence:.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("KNN — Precision-Recall Curve (Test Set)")
ax.legend(loc="best")
plt.tight_layout()
plt.show()

knn_results = pd.DataFrame(records)
print("\n=== KNN RESULTS ===")
print(knn_results.to_string(index=False))

n_test_alerts = int(np.ceil(ALERT_BUDGET * len(y_te)))
tp_gain = int(
    knn_results.loc[1, "flagged_at_risk_TP"] - knn_results.loc[0, "flagged_at_risk_TP"]
)
print(
    f"\nKNN summary at {n_test_alerts} alerts ({int(ALERT_BUDGET * 100)}% budget): "
    f"{tp_gain:+d} additional future failures/withdrawals identified with activity + submission data."
)
