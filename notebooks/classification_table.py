# =====================================================================
# Step 2 - Build the classification table
# One row per enrollment (id_student + code_module + code_presentation)
# Only information available on day CUTOFF is used
# =====================================================================
import numpy as np
import pandas as pd

PROCESSED = "C:/Users/bouba/OneDrive/Documents/open+university+learning+analytics+dataset/oulad_clean/"
CUTOFF = 28
KEY = ["id_student", "code_module", "code_presentation"]

info   = pd.read_csv(PROCESSED + "studentInfo.csv")
reg    = pd.read_csv(PROCESSED + "studentRegistration.csv")
assess = pd.read_csv(PROCESSED + "assessments.csv")
s_ass  = pd.read_csv(PROCESSED + "studentAssessment.csv")
vle    = pd.read_csv(PROCESSED + "studentVle.csv")

# =====================================================================
# 1. Students active on day CUTOFF + target
# =====================================================================
base = info.merge(reg[KEY + ["date_registration", "date_unregistration"]], on=KEY, how="left")

still_enrolled = base["date_unregistration"].isna() | (base["date_unregistration"] > CUTOFF)
registered = base["date_registration"] <= CUTOFF          # not yet registered on day CUTOFF -> out
base = base[still_enrolled & registered].copy()

base["at_risk"] = base["final_result"].isin(["Fail", "Withdrawn"]).astype(int)

PROFILE_FEATURES = ["gender", "region", "highest_education", "imd_band", "age_band",
                    "num_of_prev_attempts", "studied_credits", "disability", "date_registration"]

# =====================================================================
# 2. Activity features: clicks up to day CUTOFF
# =====================================================================
v = vle[vle["date"] <= CUTOFF]                             # FILTER first...

activity = v.groupby(KEY).agg(                             # ...then AGGREGATE per enrollment
    total_clicks=("sum_click", "sum"),
    active_days=("date", "nunique"),
    n_resources=("id_site", "nunique"),
    last_active_day=("date", "max"),
).reset_index()

before_start = v[v["date"] < 0].groupby(KEY)["sum_click"].sum().rename("clicks_before_start")
last_week = v[v["date"] > CUTOFF - 7].groupby(KEY)["sum_click"].sum().rename("clicks_last_week")
activity = activity.merge(before_start, on=KEY, how="left").merge(last_week, on=KEY, how="left")

activity["days_since_last_active"] = CUTOFF - activity["last_active_day"]
activity = activity.drop(columns="last_active_day")

# =====================================================================
# 3. Submission features: work handed in up to day CUTOFF
#    (grades are NOT used: we can't prove they were known on day CUTOFF)
# =====================================================================
s = s_ass.drop(columns=["code_module", "code_presentation"], errors="ignore").merge(
    assess[["id_assessment", "code_module", "code_presentation", "assessment_type", "date"]],
    on="id_assessment", how="left")                        # join on id_assessment -> correct module
s = s[s["date_submitted"] <= CUTOFF].copy()

s["is_late"] = s["date_submitted"] > s["date"]             # handed in after the deadline
s["days_early"] = s["date"] - s["date_submitted"]          # how many days before the deadline

subs = s.groupby(KEY).agg(
    n_submitted=("id_assessment", "nunique"),
    n_late=("is_late", "sum"),
    mean_days_early=("days_early", "mean"),
).reset_index()

# assessments due by day CUTOFF in each module (exams excluded)
due = assess[(assess["date"] <= CUTOFF) & (assess["assessment_type"] != "Exam")]
n_due = (due.groupby(["code_module", "code_presentation"])["id_assessment"]
            .nunique().rename("n_due").reset_index())

# =====================================================================
# 4. Join everything (left joins keep students with no activity)
# =====================================================================
table = (base
         .merge(activity, on=KEY, how="left")
         .merge(subs, on=KEY, how="left")
         .merge(n_due, on=["code_module", "code_presentation"], how="left"))

table["has_activity"] = table["total_clicks"].notna().astype(int)

# no record = zero (not unknown)
zero_cols = ["total_clicks", "active_days", "n_resources", "clicks_before_start",
             "clicks_last_week", "n_submitted", "n_late", "n_due"]
table[zero_cols] = table[zero_cols].fillna(0)

# never active: days since registration
never = table["days_since_last_active"].isna()
table.loc[never, "days_since_last_active"] = CUTOFF - table.loc[never, "date_registration"]

table["n_missed"] = (table["n_due"] - table["n_submitted"]).clip(lower=0)
# mean_days_early stays empty when nothing was submitted -> filled later in the model pipeline

ACTIVITY_FEATURES = ["total_clicks", "active_days", "n_resources", "clicks_before_start",
                     "clicks_last_week", "days_since_last_active", "has_activity"]
SUBMISSION_FEATURES = ["n_submitted", "n_late", "mean_days_early", "n_due", "n_missed"]

# =====================================================================
# 5. Checks
# =====================================================================
assert not table.duplicated(subset=KEY).any(), "duplicate enrollments"
assert len(table) == len(base), "rows lost or added during the joins"
assert v["date"].max() <= CUTOFF and s["date_submitted"].max() <= CUTOFF, "data after the cutoff"
assert table["at_risk"].isin([0, 1]).all()

print("Enrollments active on day", CUTOFF, ":", len(table))
print("At-risk rate:", round(table["at_risk"].mean() * 100, 1), "%")
print("No activity before day", CUTOFF, ":", (table["has_activity"] == 0).sum())
print("\nClass distribution:")
print(table["final_result"].value_counts())
print("\nAt-risk rate (%) - no activity vs some activity:")
print((table.groupby("has_activity")["at_risk"].mean() * 100).round(1))
print("\nAt-risk rate (%) - missed an assignment or not:")
print((table.groupby(table["n_missed"] > 0)["at_risk"].mean() * 100).round(1))

# =====================================================================
# 6. Save
# =====================================================================
cols = KEY + ["final_result", "at_risk"] + PROFILE_FEATURES + ACTIVITY_FEATURES + SUBMISSION_FEATURES
table[cols].to_csv(PROCESSED + "classification_table.csv", index=False)
print("\nSaved classification_table.csv", table[cols].shape)