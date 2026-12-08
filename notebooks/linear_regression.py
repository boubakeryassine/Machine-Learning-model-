# ===================== LINEAR REGRESSION (linear probability model) =====================
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix, precision_score, recall_score

# `table` = classification table from Step 2 (one row per enrollment, column at_risk)
ALERT_BUDGET, SEED = 0.10, 42
PROFILE_NUM = ["num_of_prev_attempts", "studied_credits", "date_registration"]
PROFILE_CAT = ["code_module", "gender", "region", "highest_education", "imd_band", "age_band", "disability"]
ACTIVITY_NUM = ["log_total_clicks", "active_days", "n_resources", "clicks_last_7d", "days_since_last_activity",
                "has_vle_activity", "n_submitted", "n_late", "n_missing_due", "mean_days_early"]
FEATURE_SETS = {"Profile only": PROFILE_NUM,
                "Profile + activity + submissions": PROFILE_NUM + ACTIVITY_NUM}

X, y, groups = table[PROFILE_NUM + PROFILE_CAT + ACTIVITY_NUM], table["at_risk"].to_numpy(), table["id_student"].to_numpy()

# split by student: all enrollments of a student on the same side
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
X_tr, X_te, y_tr, y_te, g_tr = X.iloc[tr], X.iloc[te], y[tr], y[te], groups[tr]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

def preprocessor(num):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), PROFILE_CAT)])

def flag_top(scores, budget=ALERT_BUDGET):
    k = int(np.ceil(budget * len(scores)))
    flags = np.zeros(len(scores), dtype=int)
    flags[np.argsort(-scores, kind="stable")[:k]] = 1
    return flags

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import Ridge

class LinearRegressionClassifier(ClassifierMixin, BaseEstimator):
    """Least-squares regression on the 0/1 target; the prediction is used as a risk score."""
    def __init__(self, alpha=1e-6):
        self.alpha = alpha
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.reg_ = Ridge(alpha=self.alpha).fit(X, y)   # alpha ~ 0 -> plain OLS
        return self
    def decision_function(self, X):
        return self.reg_.predict(X)
    def predict(self, X):
        return (self.decision_function(X) >= 0.5).astype(int)

MODEL_NAME = "Linear regression"
MODEL = LinearRegressionClassifier()
GRID = {"model__alpha": [1e-6, 0.1, 1, 10, 100, 1000, 1e4, 1e5]}

results = []
plt.figure(figsize=(6, 5))
for name, num in FEATURE_SETS.items():
    gs = GridSearchCV(Pipeline([("pre", preprocessor(num)), ("model", MODEL)]), GRID, cv=cv,
                      scoring="average_precision", n_jobs=-1)
    gs.fit(X_tr, y_tr, groups=g_tr)              # tuning on training folds only
    s = gs.best_estimator_.decision_function(X_te)  # risk score on the test set
    f = flag_top(s)
    tn, fp, fn, tp = confusion_matrix(y_te, f, labels=[0, 1]).ravel()
    results.append({"features": name, "best params": gs.best_params_, "CV AP": round(gs.best_score_, 3),
                    "test AP": round(average_precision_score(y_te, s), 3),
                    "precision@10%": round(precision_score(y_te, f), 3), "recall@10%": round(recall_score(y_te, f), 3),
                    "flagged at-risk (TP)": tp, "missed at-risk (FN)": fn, "alerts to passers (FP)": fp, "TN": tn})
    p, r, _ = precision_recall_curve(y_te, s)
    plt.plot(r, p, label=f"{name} (AP={average_precision_score(y_te, s):.3f})")
    plt.scatter(recall_score(y_te, f), precision_score(y_te, f))

plt.axhline(y_te.mean(), ls=":", c="grey", label="random")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{MODEL_NAME} — test set"); plt.legend(); plt.show()

res = pd.DataFrame(results)
print(res.to_string())
extra = res.loc[1, "flagged at-risk (TP)"] - res.loc[0, "flagged at-risk (TP)"]
print(f"\n{MODEL_NAME}: same {int(np.ceil(ALERT_BUDGET * len(y_te)))} alerts -> "
      f"{extra:+d} future failures/withdrawals identified with activity + submission data")
