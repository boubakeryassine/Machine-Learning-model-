# =====================================================================
# 02 - Choosing the prediction point
# Goal: find the day when we have enough data about students,
#       while most at-risk students are still enrolled (time to help them)
# =====================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================================
# 1. Load the clean data
# =====================================================================
PROCESSED = "C:/Users/bouba/OneDrive/Documents/open+university+learning+analytics+dataset/oulad_clean/"
FIG_DIR = PROCESSED + "figures/"
os.makedirs(FIG_DIR, exist_ok=True)

KEY = ["id_student", "code_module", "code_presentation"]
reg    = pd.read_csv(PROCESSED + "studentRegistration.csv")
vle    = pd.read_csv(PROCESSED + "studentVle.csv", usecols=KEY + ["date"])   # only the columns we need
assess = pd.read_csv(PROCESSED + "assessments.csv")

# =====================================================================
# 2. First day of online activity for each enrollment
# =====================================================================
first_click = vle.groupby(KEY)["date"].min().rename("first_click").reset_index()
reg = reg.merge(first_click, on=KEY, how="left")   # never clicked -> empty

# =====================================================================
# 3. Withdrawals
# Many students withdraw BEFORE the module starts (day <= 0).
# No prediction made during the module can help them,
# so the withdrawal curve only counts withdrawals from day 1 onward.
# =====================================================================
withdrawn = reg["date_unregistration"].dropna()
withdrawn_during = withdrawn[withdrawn > 0]

print(f"Withdrawals before the module started: {(withdrawn <= 0).mean() * 100:.1f}%")
print(f"Withdrawals during the module:         {len(withdrawn_during)}")

# =====================================================================
# 4. The two curves, day by day (day 0 to 120)
#    data_pct : % of students still enrolled who have clicked at least once
#    quit_pct : % of the withdrawals during the module that have already happened
# =====================================================================
rows = []
for day in range(0, 121):
    enrolled = reg[reg["date_unregistration"].isna() | (reg["date_unregistration"] > day)]
    rows.append({
        "day": day,
        "students_enrolled": len(enrolled),
        "data_pct": (enrolled["first_click"] <= day).mean() * 100,
        "quit_pct": (withdrawn_during <= day).mean() * 100,
    })

curve = pd.DataFrame(rows)
curve["data_gain_7d"] = curve["data_pct"].diff(7)   # growth over the last 7 days

print(curve[curve["day"].isin([0, 7, 14, 21, 28, 35, 42, 60, 90])].round(1).to_string(index=False))

# =====================================================================
# 5. First assignment deadline of each module (exams excluded)
# =====================================================================
first_deadline = (assess[assess["assessment_type"] != "Exam"]
                  .groupby(["code_module", "code_presentation"])["date"]
                  .min())
print("\nFirst assignment deadline (days):")
print(first_deadline.describe().round(1))

# =====================================================================
# 6. Choose the day: first day meeting all 3 conditions
# =====================================================================
MIN_DAY  = 14     # not before week 2
PLATEAU  = 1.0    # data curve grew < 1 point in the last week = data is "full"
MAX_QUIT = 30     # at most 30% of the withdrawals during the module already happened

ok = curve[(curve["day"] >= MIN_DAY) &
           (curve["data_gain_7d"] < PLATEAU) &
           (curve["quit_pct"] <= MAX_QUIT)]

if ok.empty:
    raise ValueError("No day meets the rule: relax PLATEAU or MAX_QUIT")

rule_day = int(ok.iloc[0]["day"])
chosen_day = int(np.ceil(rule_day / 7) * 7)   # round up to the end of that week

best = curve[curve["day"] == chosen_day].iloc[0]
print(f"\nThe rule gives day {rule_day} -> rounded to the end of week {chosen_day // 7}: day {chosen_day}")
print(f"  Students with online activity:          {best['data_pct']:.1f}%")
print(f"  Withdrawals during module already done: {best['quit_pct']:.1f}%")
print(f"  Modules with first deadline passed:     {(first_deadline <= chosen_day).mean() * 100:.0f}%")
print(f"  Students still enrolled:                {int(best['students_enrolled'])}")

# =====================================================================
# 7. Chart (saved for the report)
# =====================================================================
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(curve["day"], curve["data_pct"], label="% students with online activity")
ax.plot(curve["day"], curve["quit_pct"], label="% of withdrawals (during the module) already happened")
ax.axvspan(first_deadline.min(), first_deadline.median(), alpha=0.15, color="orange",
           label="first assignment deadlines (min → median)")
ax.axvline(chosen_day, linestyle="--", color="gray", label=f"chosen day = {chosen_day}")
ax.set_xlabel("Day of the module")
ax.set_ylabel("%")
ax.set_ylim(0, 100)
ax.set_title("Choosing the prediction point")
ax.legend(loc="center right")
plt.savefig(FIG_DIR + "prediction_point_curves.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nChart saved in", FIG_DIR)
# =====================================================================
# 8. Next step: use CUTOFF = chosen_day in the next notebooks
# =====================================================================