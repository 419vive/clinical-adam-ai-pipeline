"""
derive_adsl.py
==============
Derives ADSL (Subject-Level Analysis Dataset) for CDISC pilot study
CDISCPILOT01 (Xanomeline in Alzheimer's) following ADaM conventions.

INPUTS  : data/sdtm/{dm,ex,ds,sv,vs}.xpt
OUTPUT  : outputs/adsl_derived.csv   (one row per analysis subject, keyed by USUBJID)

DOCUMENTED ASSUMPTIONS
======================
1. SUBSETTING RULE
   Exclude ARMCD == 'Scrnfail' (screen failures).
   DM has 306 rows; 52 are screen failures -> analysis set = 254 subjects.
   Rationale: standard pilot study ADSL covers randomised subjects only.

2. TREATMENT NUMERIC CODES  (TRT01PN / TRT01AN)
   Placebo              -> 0
   Xanomeline Low Dose  -> 54   (matching the actual mg dose level)
   Xanomeline High Dose -> 81   (matching the actual mg dose level)
   These values match the EX dose amounts (54 mg / 81 mg per day),
   which are the canonical codes used in ADaM for this pilot.

3. TRTSDT / TRTEDT
   TRTSDT = earliest EXSTDTC across all EX records for that subject.
   TRTEDT = latest   EXENDTC across all EX records for that subject.
   Both stored as SAS date integers (days since 1960-01-01).
   TRTDURD = TRTEDT - TRTSDT + 1.
   EDGE CASE: Two subjects (01-705-1018, 01-705-1382) have a single EX row
   with EXSTDTC populated but EXENDTC blank.  DM.RFXENDTC is also blank for
   both.  TRTEDT, TRTDURD, and AVGDD are left as missing (NaN/null) for these
   two subjects — this is the correct clinical representation since last-dose
   date is genuinely unknown.  CUMDOSE = 0 because no complete dosing interval
   can be computed.

4. CUMDOSE
   CUMDOSE = sum over all EX intervals of (EXDOSE * interval_days),
   where interval_days = (EXENDTC - EXSTDTC).days + 1.
   PLACEBO dose in the XPT is stored as ~5.4e-79 (SAS numeric zero);
   treated as 0.0 for placebo subjects.
   AVGDD = CUMDOSE / TRTDURD.

5. HEIGHT BASELINE
   HEIGHT has exactly one record per subject in VS (all at SCREENING 1).
   No VSBLFL flag is set. We use the single available HEIGHT value as HEIGHTBL.

6. WEIGHT BASELINE
   WEIGHTBL = VSSTRESN where VSTESTCD='WEIGHT' and VSBLFL='Y'.
   One subject is missing a WEIGHT baseline record -> WEIGHTBL = NaN.

7. BMIBL
   BMIBL = WEIGHTBL / (HEIGHTBL / 100) ** 2    [standard formula, kg/m^2]
   Missing if either HEIGHTBL or WEIGHTBL is missing.

8. AGEGR1 / AGEGR1N  (age groups appropriate for an Alzheimer's study)
   Age groups:
     <65     -> AGEGR1N = 1
     65-<75  -> AGEGR1N = 2
     75-<85  -> AGEGR1N = 3
     >=85    -> AGEGR1N = 4
   Rationale: these cut-points align with common geriatric/AD trial practice
   and cover the observed range of 50-89.

9. SITEGR1 (site grouping)
   Sites with < 5 enrolled randomised subjects are pooled into group '900'
   (a conventional "other" bucket). Sites with >= 5 subjects keep their own
   SITEID as SITEGR1.
   Based on DM randomised population: site 702 (n=1) and site 706 (n=3)
   are pooled -> SITEGR1='900'; all others use their own SITEID.

10. RACEN (numeric race code)
    WHITE                          -> 1
    BLACK OR AFRICAN AMERICAN      -> 2
    ASIAN                          -> 3
    AMERICAN INDIAN OR ALASKA NATIVE -> 6
    Other / missing                -> NaN

11. SAFFL
    SAFFL='Y' if subject has at least one EX record (TRTSDT non-missing).
    All 254 randomised subjects have EX records -> SAFFL='Y' for all.

12. ITTFL
    ITTFL='Y' for all randomised subjects (same population as SAFFL here).
    Intent-to-treat = received randomised treatment assignment.

13. COMP24FL
    COMP24FL='Y' if the subject has at least one SV record with VISIT='WEEK 24'.

14. DISCONFL
    DISCONFL='Y' if the primary DISPOSITION EVENT DSDECOD != 'COMPLETED'.

15. EOSSTT (end-of-study status)
    'COMPLETED'     if DSDECOD == 'COMPLETED'
    'DISCONTINUED'  otherwise
    Source: last DSCAT='DISPOSITION EVENT' record per subject.

16. DCDECOD (primary discontinuation reason)
    The DSDECOD value from the primary disposition event.
    For completers, set to '' (empty) to match ADaM convention.

17. DCSREAS (discontinuation reason label)
    Same logic as DCDECOD but using the original DSTERM text for non-completers,
    empty for completers.

"""

import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).resolve().parents[1]
SDTM    = ROOT / "data" / "sdtm"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

SAS_EPOCH = pd.Timestamp("1960-01-01")


def sas_date(dt_series: pd.Series) -> pd.Series:
    """Convert a datetime64 Series to SAS date integer (days since 1960-01-01)."""
    return (dt_series - SAS_EPOCH).dt.days


def read_xpt(name: str) -> pd.DataFrame:
    """Read an XPT file, strip whitespace from column names and string values."""
    df = pd.read_sas(SDTM / f"{name}.xpt", format="xport", encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


# ---------------------------------------------------------------------------
# 1. Read SDTM domains
# ---------------------------------------------------------------------------
dm = read_xpt("dm")
ex = read_xpt("ex")
ds = read_xpt("ds")
sv = read_xpt("sv")
vs = read_xpt("vs")

# ---------------------------------------------------------------------------
# 2. Subset to randomised subjects only (exclude screen failures)
# ASSUMPTION #1: ARMCD == 'Scrnfail' marks screen failures.
# ---------------------------------------------------------------------------
dm_rand = dm[dm["ARMCD"] != "Scrnfail"].copy()
print(f"DM total rows       : {len(dm)}")
print(f"Screen failures     : {(dm['ARMCD'] == 'Scrnfail').sum()}")
print(f"Randomised subjects : {len(dm_rand)}")

rand_usubjids = set(dm_rand["USUBJID"])

# ---------------------------------------------------------------------------
# 3. Start ADSL from DM columns directly available
# ---------------------------------------------------------------------------
adsl = dm_rand[[
    "USUBJID", "SUBJID", "SITEID",
    "AGE", "AGEU", "SEX", "RACE", "ETHNIC",
    "ARM", "ACTARM", "ARMCD", "ACTARMCD",
    "RFSTDTC", "RFENDTC", "RFXSTDTC", "RFXENDTC",
    "DTHDTC", "DTHFL",
    "COUNTRY",
]].copy()

# ---------------------------------------------------------------------------
# 4. TRT01P, TRT01A (planned and actual treatment labels)
# ---------------------------------------------------------------------------
adsl["TRT01P"] = adsl["ARM"]
adsl["TRT01A"] = adsl["ACTARM"]

# ASSUMPTION #2: treatment numeric codes match dose levels
TRT_CODE_MAP = {
    "Placebo":              0,
    "Xanomeline Low Dose":  54,
    "Xanomeline High Dose": 81,
}
adsl["TRT01PN"] = adsl["TRT01P"].map(TRT_CODE_MAP)
adsl["TRT01AN"] = adsl["TRT01A"].map(TRT_CODE_MAP)

# ---------------------------------------------------------------------------
# 5. SITEGR1: pool sites with < 5 randomised subjects into '900'
# ASSUMPTION #9
# ---------------------------------------------------------------------------
site_counts = adsl["SITEID"].value_counts()
small_sites = set(site_counts[site_counts < 5].index)
adsl["SITEGR1"] = adsl["SITEID"].apply(
    lambda s: "900" if s in small_sites else s
)

# ---------------------------------------------------------------------------
# 6. Exposure-derived variables: TRTSDT, TRTEDT, TRTDURD, AVGDD, CUMDOSE
# ASSUMPTION #3, #4
#
# EDGE CASE: Two subjects (01-705-1018, 01-705-1382) have a single EX row
# with EXSTDTC populated but EXENDTC empty.  TRTSDT is derived from EXSTDTC.
# TRTEDT falls back to DM.RFXENDTC (end of reference exposure period) when
# all EXENDTC values for the subject are missing.  This is the standard ADaM
# approach: RFXENDTC is the protocol-anchor date for last exposure.
# ---------------------------------------------------------------------------
ex_rand = ex[ex["USUBJID"].isin(rand_usubjids)].copy()

# Parse dates
ex_rand["EXSTDT"] = pd.to_datetime(ex_rand["EXSTDTC"], errors="coerce")
ex_rand["EXENDT"] = pd.to_datetime(ex_rand["EXENDTC"], errors="coerce")

# For CUMDOSE interval: only count rows where BOTH start AND end are available
ex_rand["INTERVAL_DAYS"] = ex_rand.apply(
    lambda r: (r["EXENDT"] - r["EXSTDT"]).days + 1
    if pd.notna(r["EXSTDT"]) and pd.notna(r["EXENDT"]) else 0,
    axis=1,
)

# Treat PLACEBO dose (~5.4e-79 in XPT) as 0
PLACEBO_THRESHOLD = 1e-10
ex_rand["EXDOSE_CLEAN"] = ex_rand["EXDOSE"].where(
    ex_rand["EXDOSE"] >= PLACEBO_THRESHOLD, 0.0
)

# CUMDOSE: sum of dose * interval days per subject
ex_rand["DOSE_DAYS"] = ex_rand["EXDOSE_CLEAN"] * ex_rand["INTERVAL_DAYS"]
cum = ex_rand.groupby("USUBJID").agg(
    TRTSDT_DT=("EXSTDT", "min"),
    TRTEDT_DT=("EXENDT", "max"),   # NaT when all EXENDTC blank
    CUMDOSE=("DOSE_DAYS", "sum"),
).reset_index()

# Fallback: for subjects where TRTEDT_DT is NaT (no EXENDTC),
# attempt to use DM.RFXENDTC (reference exposure end date) as TRTEDT.
# For 01-705-1018 and 01-705-1382, RFXENDTC is also blank, so TRTEDT
# remains NaT -> TRTDURD and AVGDD also remain missing (correct behavior).
dm_rfx = dm_rand[["USUBJID", "RFXENDTC"]].copy()
dm_rfx["RFXENDDT"] = pd.to_datetime(dm_rfx["RFXENDTC"], errors="coerce")
cum = cum.merge(dm_rfx[["USUBJID", "RFXENDDT"]], on="USUBJID", how="left")
cum["TRTEDT_DT"] = cum["TRTEDT_DT"].fillna(cum["RFXENDDT"])

# Convert to SAS dates
cum["TRTSDT"] = sas_date(cum["TRTSDT_DT"]).astype("Int64")
cum["TRTEDT"] = sas_date(cum["TRTEDT_DT"]).astype("Int64")
cum["TRTDURD"] = (cum["TRTEDT"] - cum["TRTSDT"] + 1).astype("Int64")
cum["AVGDD"] = (cum["CUMDOSE"] / cum["TRTDURD"]).round(4)
cum["CUMDOSE"] = cum["CUMDOSE"].round(1)

adsl = adsl.merge(
    cum[["USUBJID", "TRTSDT", "TRTEDT", "TRTDURD", "CUMDOSE", "AVGDD"]],
    on="USUBJID", how="left"
)

# ---------------------------------------------------------------------------
# 7. SAFFL, ITTFL
# ASSUMPTION #11, #12
# ---------------------------------------------------------------------------
adsl["SAFFL"] = adsl["TRTSDT"].notna().map({True: "Y", False: "N"})
adsl["ITTFL"] = "Y"  # all randomised subjects are ITT

# ---------------------------------------------------------------------------
# 8. Baseline vitals: HEIGHTBL, WEIGHTBL, BMIBL
# ASSUMPTION #5, #6, #7
# ---------------------------------------------------------------------------
vs_rand = vs[vs["USUBJID"].isin(rand_usubjids)].copy()

# HEIGHT: one record per subject (no VSBLFL=Y; use the single record)
ht = (
    vs_rand[vs_rand["VSTESTCD"] == "HEIGHT"]
    [["USUBJID", "VSSTRESN"]]
    .rename(columns={"VSSTRESN": "HEIGHTBL"})
)

# WEIGHT: use VSBLFL='Y'
wt = (
    vs_rand[(vs_rand["VSTESTCD"] == "WEIGHT") & (vs_rand["VSBLFL"] == "Y")]
    [["USUBJID", "VSSTRESN"]]
    .rename(columns={"VSSTRESN": "WEIGHTBL"})
)

adsl = adsl.merge(ht, on="USUBJID", how="left")
adsl = adsl.merge(wt, on="USUBJID", how="left")

adsl["BMIBL"] = (
    adsl["WEIGHTBL"] / (adsl["HEIGHTBL"] / 100) ** 2
).round(1)

# ---------------------------------------------------------------------------
# 9. Age groups: AGEGR1, AGEGR1N
# ASSUMPTION #8
# ---------------------------------------------------------------------------
def age_group(age):
    if pd.isna(age):
        return None, None
    age = int(age)
    if age < 65:
        return "<65", 1
    elif age < 75:
        return "65-<75", 2
    elif age < 85:
        return "75-<85", 3
    else:
        return ">=85", 4

adsl[["AGEGR1", "AGEGR1N"]] = adsl["AGE"].apply(
    lambda a: pd.Series(age_group(a))
)

# ---------------------------------------------------------------------------
# 10. RACEN (numeric race code)
# ASSUMPTION #10
# ---------------------------------------------------------------------------
RACE_MAP = {
    "WHITE":                           1,
    "BLACK OR AFRICAN AMERICAN":       2,
    "ASIAN":                           3,
    "AMERICAN INDIAN OR ALASKA NATIVE": 6,
}
adsl["RACEN"] = adsl["RACE"].map(RACE_MAP)

# ---------------------------------------------------------------------------
# 11. COMP24FL: completed WEEK 24 visit
# ASSUMPTION #13
# ---------------------------------------------------------------------------
sv_rand = sv[sv["USUBJID"].isin(rand_usubjids)].copy()
week24_subj = set(sv_rand[sv_rand["VISIT"] == "WEEK 24"]["USUBJID"])
adsl["COMP24FL"] = adsl["USUBJID"].apply(
    lambda u: "Y" if u in week24_subj else "N"
)

# ---------------------------------------------------------------------------
# 12. Disposition-derived variables: EOSSTT, DCDECOD, DCSREAS, DISCONFL, DTHFL
# ASSUMPTION #14, #15, #16, #17
# ---------------------------------------------------------------------------
disp = ds[
    (ds["DSCAT"] == "DISPOSITION EVENT") & (ds["USUBJID"].isin(rand_usubjids))
].copy()

# Take the primary disposition event per subject.
# For subjects with multiple DISPOSITION EVENT rows, use the record with
# the LATEST DSSTDTC (chronologically last disposition event).
disp_sorted = disp.sort_values("DSSTDTC")
disp_primary = disp_sorted.groupby("USUBJID").last().reset_index()

# EOSSTT
disp_primary["EOSSTT"] = disp_primary["DSDECOD"].apply(
    lambda d: "COMPLETED" if d == "COMPLETED" else "DISCONTINUED"
)

# DCDECOD: blank for completers, DSDECOD for discontinuers
disp_primary["DCDECOD"] = disp_primary.apply(
    lambda r: "" if r["DSDECOD"] == "COMPLETED" else r["DSDECOD"], axis=1
)

# DCSREAS: blank for completers, DSTERM for discontinuers
disp_primary["DCSREAS"] = disp_primary.apply(
    lambda r: "" if r["DSDECOD"] == "COMPLETED" else r["DSTERM"], axis=1
)

adsl = adsl.merge(
    disp_primary[["USUBJID", "EOSSTT", "DCDECOD", "DCSREAS"]],
    on="USUBJID", how="left"
)

# DISCONFL: 'Y' if discontinued
adsl["DISCONFL"] = (adsl["EOSSTT"] == "DISCONTINUED").map({True: "Y", False: "N"})

# DTHFL already in DM; fill blanks with 'N' for clarity (non-death subjects have '')
adsl["DTHFL"] = adsl["DTHFL"].replace("", "N")

# ---------------------------------------------------------------------------
# 13. Final column ordering (match target variable list order)
# ---------------------------------------------------------------------------
ORDERED_COLS = [
    "USUBJID", "SUBJID", "SITEID", "SITEGR1",
    "ARM", "TRT01P", "TRT01PN", "TRT01A", "TRT01AN",
    "TRTSDT", "TRTEDT", "TRTDURD", "AVGDD", "CUMDOSE",
    "AGE", "AGEGR1", "AGEGR1N", "AGEU",
    "RACE", "RACEN", "SEX", "ETHNIC",
    "SAFFL", "ITTFL", "COMP24FL", "DISCONFL",
    "DTHFL", "HEIGHTBL", "WEIGHTBL", "BMIBL",
    "EOSSTT", "DCDECOD", "DCSREAS",
    # Extra DM context cols kept for traceability
    "ACTARM", "ARMCD", "ACTARMCD",
    "RFSTDTC", "RFENDTC", "RFXSTDTC", "RFXENDTC",
    "DTHDTC", "COUNTRY",
]
# Keep only cols that exist
final_cols = [c for c in ORDERED_COLS if c in adsl.columns]
adsl = adsl[final_cols]

# ---------------------------------------------------------------------------
# 14. Verify one row per USUBJID
# ---------------------------------------------------------------------------
assert adsl["USUBJID"].is_unique, "ERROR: duplicate USUBJIDs in ADSL!"
print(f"\nADSL row count (one per subject): {len(adsl)}")

# ---------------------------------------------------------------------------
# 15. Write output
# ---------------------------------------------------------------------------
out_path = OUTPUTS / "adsl_derived.csv"
adsl.to_csv(out_path, index=False)
print(f"Output written to: {out_path}")

# ---------------------------------------------------------------------------
# 16. Quick summary
# ---------------------------------------------------------------------------
print("\n--- Variable summary ---")
for col in ORDERED_COLS[:34]:  # target vars only
    n_miss = adsl[col].isna().sum() if col in adsl.columns else "MISSING_COL"
    print(f"  {col:<12} {'present' if col in adsl.columns else 'ABSENT':8}  missing={n_miss}")

print("\n--- EOSSTT distribution ---")
print(adsl["EOSSTT"].value_counts())
print("\n--- DCDECOD (non-completers) ---")
print(adsl[adsl["DCDECOD"] != ""]["DCDECOD"].value_counts())
print("\n--- TRT01P distribution ---")
print(adsl["TRT01P"].value_counts())
print("\n--- AGEGR1 distribution ---")
print(adsl["AGEGR1"].value_counts().sort_index())
print("\n--- SITEGR1 distribution ---")
print(adsl["SITEGR1"].value_counts())
print("\n--- BMI sample ---")
print(adsl[["USUBJID", "HEIGHTBL", "WEIGHTBL", "BMIBL"]].head(5))
