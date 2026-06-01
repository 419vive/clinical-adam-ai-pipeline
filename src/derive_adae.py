"""
derive_adae.py — ADaM ADAE derivation for CDISCPILOT01 (Xanomeline / Alzheimer's)
===================================================================================
Source datasets (SDTM):
    data/sdtm/ae.xpt      1191 AE records
    data/sdtm/dm.xpt      306  demographic records (includes screen failures)
    data/sdtm/ex.xpt      591  exposure records
    data/sdtm/suppdm.xpt  supplemental DM (contains SAFETY flag → SAFFL)

Output:
    outputs/adae_derived.csv  one row per AE record, keyed USUBJID + AESEQ

Conventions followed
--------------------
* SAS epoch: 1960-01-01  (integer offset for all ADaM numeric dates).
* Study day: positive side starts at 1 on reference start date; day 0 does not
  exist.  Formula: if date >= TRTSDT → ASTDY = (date - TRTSDT).days + 1
                   if date  < TRTSDT → ASTDY = (date - TRTSDT).days        (negative)
* TRTEMFL rule (documented): an AE is treatment-emergent when
      ASTDT >= TRTSDT  (start of AE on or after first dose).
  The "worsening pre-existing AE" extension is NOT implemented because
  SDTM does not include a baseline-severity companion record for each AE,
  and no SUPPAE variable encodes a pre-treatment baseline flag in this
  dataset.  Implementing it would require an unverifiable assumption about
  which SDTM records represent a worsened pre-existing condition.
  This approach is the standard FDA-aligned definition for most industry
  submissions when no pre-existing flag is supplied.
* Partial AESTDTC handling: if AESTDTC is year-only ("YYYY") or year-month
  ("YYYY-MM"), it is imputed as the FIRST day of the missing component
  (e.g. "2012-02" → "2012-02-01").  ASTDT is then set but flagged as
  imputed by the presence of a partial source date; no additional imputation
  flag variable is added here.  AEs where AESTDTC is fully missing (none in
  this dataset) would have ASTDT = NaN and TRTEMFL = '' (not flagged).
* TRTA / TRTAN mapping:
      'Placebo'              → TRTAN = 0
      'Xanomeline Low Dose'  → TRTAN = 54
      'Xanomeline High Dose' → TRTAN = 81
  Rationale: doses are 54 mg/day (low) and 81 mg/day (high) per the
  CDISCPILOT01 protocol.  Screen failures (ACTARM = 'Screen Failure')
  are excluded from TRTAN mapping and carry TRTA = 'Screen Failure'.
* AGEGR1 cutpoints:  <65 / 65-80 / >80  (CDISCPILOT01 standard grouping).
* SAFFL: sourced from SUPPDM QNAM='SAFETY', QVAL value.  Subjects not
  appearing in SUPPDM SAFETY rows have SAFFL = '' (not in safety population).
* TRTSDT: earliest EXSTDTC per subject (all EXSTDTC are full YYYY-MM-DD dates).
* TRTEDT: latest EXENDTC per subject; for the 6 subjects with empty EXENDTC
  on their last exposure record, TRTEDT is set from the latest non-empty
  EXENDTC.  If a subject's ONLY exposure record has an empty EXENDTC,
  TRTEDT = NaN.
* Occurrence flags (AOCCFL, AOCCSFL, AOCCPFL): tie-breaking order is
  (ASTDT ascending, AESEQ ascending).  The flag is 'Y' for the
  chronologically first record; all others are blank.
  AOCCFL   = first occurrence per subject (any AE).
  AOCCSFL  = first occurrence per subject per body system (AEBODSYS).
  AOCCPFL  = first occurrence per subject per preferred term (AEDECOD).
* ADURN / ADURU: ADURN = AENDT - ASTDT + 1 (both dates must be non-missing).
  ADURU = 'DAYS'.  If either date is missing, ADURN = NaN and ADURU = 'DAYS'.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
SDTM_DIR = ROOT / "data" / "sdtm"
OUT_DIR  = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

SAS_EPOCH = pd.Timestamp("1960-01-01")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def read_xpt(fname: str) -> pd.DataFrame:
    """Read an SAS xport file; strip whitespace from all string columns."""
    df = pd.read_sas(SDTM_DIR / fname, format="xport", encoding="latin-1")
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


def impute_partial_date(dtc: str) -> str:
    """
    Impute a partial ISO date string to a full YYYY-MM-DD string.
    'YYYY'    → 'YYYY-01-01'
    'YYYY-MM' → 'YYYY-MM-01'
    'YYYY-MM-DD' → unchanged
    '' / NaN  → '' (propagate missing)
    """
    if not dtc or pd.isna(dtc):
        return ""
    dtc = str(dtc).strip()
    if len(dtc) == 4:    # year only
        return dtc + "-01-01"
    elif len(dtc) == 7:  # year-month
        return dtc + "-01"
    return dtc  # full or already longer


def to_sas_date(dtc_series: pd.Series) -> pd.Series:
    """
    Convert an ISO date string column to SAS date (integer days since 1960-01-01).
    Partial dates must have already been imputed before calling this.
    Empty strings map to NaN.
    """
    def _convert(v):
        if not v or pd.isna(v):
            return np.nan
        try:
            return (pd.Timestamp(v) - SAS_EPOCH).days
        except Exception:
            return np.nan
    return dtc_series.apply(_convert)


def study_day(date_num: pd.Series, trtsdt_num: pd.Series) -> pd.Series:
    """
    Compute study day relative to TRTSDT numeric (SAS date integers).
    day >= TRTSDT  → (date - TRTSDT) + 1   (positive, starts at 1)
    day <  TRTSDT  → (date - TRTSDT)        (negative, no zero)
    NaN if either operand is NaN.
    """
    diff = date_num - trtsdt_num
    result = np.where(
        diff.isna() | trtsdt_num.isna(),
        np.nan,
        np.where(diff >= 0, diff + 1, diff)
    )
    return pd.Series(result, index=date_num.index)


def first_occurrence_flag(df: pd.DataFrame, group_cols: list) -> pd.Series:
    """
    Return a Series of 'Y' / '' indicating whether each row is the
    chronologically first occurrence within its group.
    Ordering: ASTDT ascending, then AESEQ ascending (tie-break).
    """
    ranked = df.sort_values(["ASTDT", "AESEQ"]).groupby(group_cols).cumcount()
    # cumcount is 0 for the first record in each group
    return ranked.apply(lambda x: "Y" if x == 0 else "")


# ---------------------------------------------------------------------------
# 1. Load SDTM datasets
# ---------------------------------------------------------------------------
print("Loading SDTM datasets …")
ae     = read_xpt("ae.xpt")
dm     = read_xpt("dm.xpt")
ex     = read_xpt("ex.xpt")
suppdm = read_xpt("suppdm.xpt")

print(f"  AE rows  : {len(ae)}")
print(f"  DM rows  : {len(dm)}")
print(f"  EX rows  : {len(ex)}")

# ---------------------------------------------------------------------------
# 2. Derive subject-level variables from DM
# ---------------------------------------------------------------------------
# Keep columns needed; exclude screen failures later via SAFFL join
dm_sub = dm[["USUBJID", "AGE", "SEX", "RACE", "ACTARM", "ARMCD"]].copy()

# AGEGR1 — three-band categorisation used in CDISCPILOT01 TLFs
def agegr1(age):
    if pd.isna(age):
        return ""
    if age < 65:
        return "<65"
    elif age <= 80:
        return "65-80"
    else:
        return ">80"

dm_sub["AGEGR1"] = dm_sub["AGE"].apply(agegr1)

# TRTA = ACTARM (actual treatment arm)
dm_sub["TRTA"] = dm_sub["ACTARM"]

# TRTAN numeric code (dose in mg/day)
trtan_map = {
    "Placebo"              : 0,
    "Xanomeline Low Dose"  : 54,
    "Xanomeline High Dose" : 81,
}
dm_sub["TRTAN"] = dm_sub["ACTARM"].map(trtan_map)  # NaN for Screen Failure

# ---------------------------------------------------------------------------
# 3. SAFFL from SUPPDM
# ---------------------------------------------------------------------------
# SUPPDM QNAM='SAFETY', QVAL='Y' identifies subjects in the safety population
saffl_df = (
    suppdm.loc[suppdm["QNAM"] == "SAFETY", ["USUBJID", "QVAL"]]
    .rename(columns={"QVAL": "SAFFL"})
    .drop_duplicates("USUBJID")
)

# ---------------------------------------------------------------------------
# 4. Treatment dates from EX
# ---------------------------------------------------------------------------
# TRTSDT = earliest EXSTDTC per subject  (all EXSTDTC are complete YYYY-MM-DD)
# TRTEDT = latest  EXENDTC per subject   (6 rows have empty EXENDTC; skip those)

ex_dates = ex[["USUBJID", "EXSTDTC", "EXENDTC"]].copy()

# Convert to datetime for min/max; coerce empty strings to NaT
ex_dates["EXSTDT_dt"] = pd.to_datetime(ex_dates["EXSTDTC"], errors="coerce")
ex_dates["EXENDT_dt"] = pd.to_datetime(
    ex_dates["EXENDTC"].replace("", pd.NaT), errors="coerce"
)

trt_dates = (
    ex_dates.groupby("USUBJID")
    .agg(
        TRTSDT_dt=("EXSTDT_dt", "min"),
        TRTEDT_dt=("EXENDT_dt", "max"),   # max ignores NaT in pandas 2.x
    )
    .reset_index()
)

# Convert to SAS date integers
trt_dates["TRTSDT"] = (trt_dates["TRTSDT_dt"] - SAS_EPOCH).dt.days
trt_dates["TRTEDT"] = (trt_dates["TRTEDT_dt"] - SAS_EPOCH).dt.days

trt_dates = trt_dates[["USUBJID", "TRTSDT", "TRTEDT"]]

# ---------------------------------------------------------------------------
# 5. Merge subject-level data onto AE
# ---------------------------------------------------------------------------
adae = ae.copy()

adae = adae.merge(dm_sub, on="USUBJID", how="left")
adae = adae.merge(saffl_df, on="USUBJID", how="left")
adae["SAFFL"] = adae["SAFFL"].fillna("")
adae = adae.merge(trt_dates, on="USUBJID", how="left")

# ---------------------------------------------------------------------------
# 6. Date derivations
# ---------------------------------------------------------------------------
# Impute partial AESTDTC before numeric conversion
adae["AESTDTC_imp"] = adae["AESTDTC"].apply(impute_partial_date)
adae["AEENDTC_imp"] = adae["AEENDTC"].apply(impute_partial_date)

# Numeric (SAS) dates
adae["ASTDT"] = to_sas_date(adae["AESTDTC_imp"])
adae["AENDT"] = to_sas_date(adae["AEENDTC_imp"])

# Study days (re-derived from numeric dates so they align with ADaM standard)
adae["ASTDY"] = study_day(adae["ASTDT"], adae["TRTSDT"])
adae["AENDY"] = study_day(adae["AENDT"], adae["TRTSDT"])

# Duration
adae["ADURN"] = np.where(
    adae["ASTDT"].notna() & adae["AENDT"].notna(),
    adae["AENDT"] - adae["ASTDT"] + 1,
    np.nan
)
adae["ADURU"] = "DAYS"  # always populated even when ADURN is missing (ADaM convention)

# ---------------------------------------------------------------------------
# 7. TRTEMFL — treatment-emergent flag
# ---------------------------------------------------------------------------
# Rule: TRTEMFL = 'Y' when ASTDT >= TRTSDT (AE starts on or after first dose).
# See module docstring for the rationale on not implementing the
# worsening pre-existing AE extension.
adae["TRTEMFL"] = np.where(
    adae["ASTDT"].notna() & adae["TRTSDT"].notna() & (adae["ASTDT"] >= adae["TRTSDT"]),
    "Y",
    ""
)

# ---------------------------------------------------------------------------
# 8. Occurrence flags
# ---------------------------------------------------------------------------
# Sort once for all flag derivations: ASTDT asc, AESEQ asc
adae = adae.sort_values(["USUBJID", "ASTDT", "AESEQ"]).reset_index(drop=True)

# AOCCFL: first occurrence per subject
adae["_rank_subj"] = adae.groupby("USUBJID").cumcount()
adae["AOCCFL"] = adae["_rank_subj"].apply(lambda x: "Y" if x == 0 else "")

# AOCCSFL: first occurrence per subject × body system
adae["_rank_soc"] = adae.groupby(["USUBJID", "AEBODSYS"]).cumcount()
adae["AOCCSFL"] = adae["_rank_soc"].apply(lambda x: "Y" if x == 0 else "")

# AOCCPFL: first occurrence per subject × preferred term
adae["_rank_pt"] = adae.groupby(["USUBJID", "AEDECOD"]).cumcount()
adae["AOCCPFL"] = adae["_rank_pt"].apply(lambda x: "Y" if x == 0 else "")

# ---------------------------------------------------------------------------
# 9. Select and order output columns
# ---------------------------------------------------------------------------
out_cols = [
    # Keys & identifiers
    "USUBJID", "AESEQ",
    # Treatment
    "TRTA", "TRTAN",
    # Demographics
    "AGE", "AGEGR1", "RACE", "SEX",
    # Flags & dates (subject-level)
    "SAFFL", "TRTSDT", "TRTEDT",
    # AE dates & study days
    "ASTDT", "ASTDY", "AENDT", "AENDY",
    # Duration
    "ADURN", "ADURU",
    # AE classification
    "AEDECOD", "AEBODSYS", "AESOC",
    # AE severity / seriousness / relationship / outcome
    "AESEV", "AESER", "AEREL", "AEOUT",
    # Flags
    "TRTEMFL", "AOCCFL", "AOCCSFL", "AOCCPFL",
]

# Ensure all expected columns exist (add blank if derivation produced nothing)
for col in out_cols:
    if col not in adae.columns:
        adae[col] = ""

adae_out = adae[out_cols].copy()

# ---------------------------------------------------------------------------
# 10. Write output
# ---------------------------------------------------------------------------
out_path = OUT_DIR / "adae_derived.csv"
adae_out.to_csv(out_path, index=False)
print(f"\nWrote {len(adae_out)} rows to {out_path}")

# ---------------------------------------------------------------------------
# 11. QC summary
# ---------------------------------------------------------------------------
print("\n--- QC Summary ---")
# Re-read with keep_default_na=False so blank cells stay as '' not NaN
_qc = pd.read_csv(out_path, keep_default_na=False)
print(f"Total rows              : {len(_qc)}")
print(f"Unique USUBJID          : {_qc['USUBJID'].nunique()}")
print(f"TRTEMFL='Y'             : {(_qc['TRTEMFL'] == 'Y').sum()}")
print(f"TRTEMFL='' (pre-dose)   : {(_qc['TRTEMFL'] == '').sum()}")
print(f"ASTDT missing           : {_qc['ASTDT'].isna().sum()}")
print(f"AENDT missing           : {(_qc['AENDT'] == '').sum()}")
print(f"TRTSDT missing          : {_qc['TRTSDT'].isna().sum()}")
print(f"SAFFL='Y'               : {(_qc['SAFFL'] == 'Y').sum()}")
print(f"AOCCFL='Y'              : {(_qc['AOCCFL'] == 'Y').sum()}")
print(f"AOCCSFL='Y'             : {(_qc['AOCCSFL'] == 'Y').sum()}")
print(f"AOCCPFL='Y'             : {(_qc['AOCCPFL'] == 'Y').sum()}")
print(f"TRTAN missing           : {(_qc['TRTAN'] == '').sum()}")
print()
print("TRTA distribution:")
print(_qc["TRTA"].value_counts(dropna=False))
print()
print("AESEV distribution:")
print(_qc["AESEV"].value_counts(dropna=False))
print()
print("TRTEMFL by TRTA:")
print(_qc.groupby(["TRTA", "TRTEMFL"]).size().unstack(fill_value=0))
