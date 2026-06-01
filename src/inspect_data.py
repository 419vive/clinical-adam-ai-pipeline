"""Inspect CDISC pilot SDTM input + reference ADaM structure."""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SDTM = BASE / "data" / "sdtm"
ADAM = BASE / "data" / "adam_reference"


def load(p):
    df = pd.read_sas(p, format="xport", encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    return df


print("=" * 70)
print("SDTM INPUTS")
for f in ["dm", "ex", "ds", "ae", "sv", "suppdm", "suppae"]:
    df = load(SDTM / f"{f}.xpt")
    print(f"\n[{f.upper()}] shape={df.shape}")
    print("  cols:", list(df.columns))

print("\n" + "=" * 70)
print("REFERENCE ADaM")
for f in ["adsl", "adae"]:
    df = load(ADAM / f"{f}.xpt")
    print(f"\n[{f.upper()}] shape={df.shape}")
    print("  cols:", list(df.columns))

# Consistency check
dm = load(SDTM / "dm.xpt")
adsl = load(ADAM / "adsl.xpt")
print("\n" + "=" * 70)
print("CONSISTENCY")
print("DM unique USUBJID:", dm["USUBJID"].nunique())
print("ADSL unique USUBJID:", adsl["USUBJID"].nunique())
print("USUBJID overlap:", len(set(dm["USUBJID"]) & set(adsl["USUBJID"])))
print("\nADSL key sample:")
keep = [c for c in ["USUBJID", "ARM", "TRT01P", "TRT01A", "AGE", "SEX", "RACE",
                     "SAFFL", "ITTFL", "TRTSDT", "TRTEDT", "TRTDURD"] if c in adsl.columns]
print(adsl[keep].head(5).to_string())
