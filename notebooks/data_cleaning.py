import pandas as pd
import numpy as np
import os

DATA_DIR = "C://Users//bouba//OneDrive//Documents//open+university+learning+analytics+dataset//"   # CHANGED: forward slashes
OUT = "C://Users//bouba//OneDrive//Documents//open+university+learning+analytics+dataset//oulad_clean//"
os.makedirs(OUT, exist_ok=True)

KEY = ["id_student", "code_module", "code_presentation"]   # NEW: the enrollment key, used several times

# ------------------------------------------------------------------
# 1. Load
# ------------------------------------------------------------------
info    = pd.read_csv(DATA_DIR + "studentInfo.csv",         na_values=["?", ""])
reg     = pd.read_csv(DATA_DIR + "studentRegistration.csv", na_values=["?", ""])
assess  = pd.read_csv(DATA_DIR + "assessments.csv",         na_values=["?", ""])
s_ass   = pd.read_csv(DATA_DIR + "studentAssessment.csv",   na_values=["?", ""])
vle     = pd.read_csv(DATA_DIR + "studentVle.csv",          na_values=["?", ""])
courses = pd.read_csv(DATA_DIR + "courses.csv")

# ------------------------------------------------------------------
# 2. Overview: shape, types, missing values, duplicates
# ------------------------------------------------------------------
tables = {"studentInfo": info, "studentRegistration": reg, "assessments": assess,
          "studentAssessment": s_ass, "studentVle": vle, "courses": courses}

for name, df in tables.items():
    print("=" * 60)
    print(name, "→", df.shape[0], "rows,", df.shape[1], "columns")
    print("\nColumn types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    missing = df.isna().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "none")
    print("\nExact duplicate rows:", df.duplicated().sum())

log = {}   # NEW: keeps every number for the report

# ------------------------------------------------------------------
# 3. Fix text values
# ------------------------------------------------------------------
text_cols = ["code_module", "code_presentation", "gender", "region", "highest_education",
             "imd_band", "age_band", "disability", "final_result"]
for c in text_cols:                                              # NEW: remove extra spaces
    info[c] = info[c].str.strip()

log["imd '10-20' fixed"] = (info["imd_band"] == "10-20").sum()
info["imd_band"] = info["imd_band"].replace({"10-20": "10-20%"})  # NEW: same value written 2 ways

# ------------------------------------------------------------------
# 4. Duplicates
# ------------------------------------------------------------------
for name, df in [("info", info), ("reg", reg), ("assess", assess),
                 ("s_ass", s_ass), ("courses", courses)]:
    log[f"{name} duplicates removed"] = df.duplicated().sum()

info    = info.drop_duplicates()
reg     = reg.drop_duplicates()
assess  = assess.drop_duplicates()
s_ass   = s_ass.drop_duplicates()
courses = courses.drop_duplicates()

# CHANGED: studentVle → sum the clicks instead of deleting rows
# (same student + page + day on several rows = several visits, not errors)
rows_before = len(vle)
vle = vle.groupby(KEY + ["id_site", "date"], as_index=False)["sum_click"].sum()
log["vle rows merged"] = rows_before - len(vle)

# ------------------------------------------------------------------
# 5. Missing values
# ------------------------------------------------------------------
# date_unregistration: keep empty, add a 0/1 column
reg["withdrew"] = reg["date_unregistration"].notna().astype(int)

# assessments.date: fill with the course length
log["exam dates filled"] = assess["date"].isna().sum()
assess = assess.merge(courses, on=["code_module", "code_presentation"], how="left")
assess["date"] = assess["date"].fillna(assess["module_presentation_length"])
assess = assess.drop(columns="module_presentation_length")

# imd_band: "Unknown" category
log["imd_band set to Unknown"] = info["imd_band"].isna().sum()
info["imd_band"] = info["imd_band"].fillna("Unknown")

# date_registration: drop the few empty rows
log["reg rows dropped (no registration date)"] = reg["date_registration"].isna().sum()
reg = reg.dropna(subset=["date_registration"])

# NEW: keep the same students in info and reg
before = len(info)
info = info.merge(reg[KEY], on=KEY, how="inner")
log["info rows dropped (no registration row)"] = before - len(info)

# score: leave it (grades not used)

# ------------------------------------------------------------------
# 6. Other fixes
# ------------------------------------------------------------------
# NEW: banked results were carried over from an earlier attempt → not real submissions
log["banked submissions removed"] = (s_ass["is_banked"] == 1).sum()
s_ass = s_ass[s_ass["is_banked"] == 0]

# NEW: keep only clicks and submissions of students that exist in info
before = len(vle)
vle = vle.merge(info[KEY], on=KEY, how="inner")
log["vle rows of unknown students removed"] = before - len(vle)

s_ass = s_ass.merge(assess[["id_assessment", "code_module", "code_presentation"]],
                    on="id_assessment", how="left")
before = len(s_ass)
s_ass = s_ass.merge(info[KEY], on=KEY, how="inner")
log["submissions of unknown students removed"] = before - len(s_ass)

# ------------------------------------------------------------------
# 7. Data types
# ------------------------------------------------------------------
for c in text_cols:                                              # NEW: text → category
    info[c] = info[c].astype("category")
reg["date_registration"]   = reg["date_registration"].astype("Int64")     # NEW: 25 instead of 25.0
reg["date_unregistration"] = reg["date_unregistration"].astype("Int64")
assess["date"]             = assess["date"].astype("Int64")
vle["date"]      = vle["date"].astype("int16")                   # NEW: smaller types, less memory
vle["sum_click"] = vle["sum_click"].astype("int32")

# ------------------------------------------------------------------
# 8. Final checks (stop if something is wrong)
# ------------------------------------------------------------------
assert not info.duplicated(subset=KEY).any(),  "duplicate students in info"
assert not reg.duplicated(subset=KEY).any(),   "duplicate students in reg"
assert len(info) == len(reg),                  "info and reg don't have the same students"
assert "10-20" not in info["imd_band"].values, "imd_band not fixed"
assert info.isna().sum().sum() == 0,           "info still has missing values"
assert assess["date"].notna().all(),           "assessment dates still missing"

# ------------------------------------------------------------------
# 9. Save
# ------------------------------------------------------------------
info.to_csv(OUT + "studentInfo.csv", index=False)
reg.to_csv(OUT + "studentRegistration.csv", index=False)
assess.to_csv(OUT + "assessments.csv", index=False)
s_ass.to_csv(OUT + "studentAssessment.csv", index=False)
vle.to_csv(OUT + "studentVle.csv", index=False)
courses.to_csv(OUT + "courses.csv", index=False)

# NEW: one summary of everything that was changed
print("\nCLEANING SUMMARY")
for k, v in log.items():
    print(f"  {k}: {v}")
print("Saved in", OUT)
