"""Independent QC: diff AI-derived ADaM against the hidden reference answer key.

This is run by a process that did NOT write the derivations, mirroring real
independent double-programming QC. Reports honest per-variable and overall
match rates.
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
REF = BASE / "data" / "adam_reference"
OUT = BASE / "outputs"


def load_xpt(p):
    df = pd.read_sas(p, format="xport", encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].str.strip()
    return df


def norm_num(s):
    return pd.to_numeric(s, errors="coerce")


def col_match(a, b):
    """Return boolean Series: does derived (a) match reference (b) cell-by-cell."""
    both_na = a.isna() & b.isna()
    an, bn = norm_num(a), norm_num(b)
    numeric_frac = (an.notna() | a.isna()).mean()
    if numeric_frac > 0.95:  # treat as numeric
        close = np.isclose(an.fillna(np.inf), bn.fillna(np.inf), atol=0.01)
        return both_na | (close & ~(a.isna() ^ b.isna()))
    sa = a.astype(str).str.strip().str.upper().replace({"NAN": "", "NONE": ""})
    sb = b.astype(str).str.strip().str.upper().replace({"NAN": "", "NONE": ""})
    return both_na | (sa == sb)


def compare(ref, der, keys, label):
    print("\n" + "=" * 72)
    print(f"  {label}")
    print("=" * 72)
    ref = ref.set_index(keys)
    der = der.set_index(keys)
    common_subj = ref.index.intersection(der.index)
    print(f"reference rows: {len(ref)} | derived rows: {len(der)} | key-matched: {len(common_subj)}")
    print(f"reference-only keys: {len(ref.index.difference(der.index))} | derived-only keys: {len(der.index.difference(ref.index))}")
    ref2 = ref.loc[common_subj].sort_index()
    der2 = der.loc[common_subj].sort_index()
    common_cols = [c for c in der2.columns if c in ref2.columns]
    rows = []
    total_cells = total_match = 0
    for c in common_cols:
        m = col_match(der2[c].reset_index(drop=True), ref2[c].reset_index(drop=True))
        rate = m.mean()
        rows.append((c, rate, len(m)))
        total_cells += len(m)
        total_match += m.sum()
    res = pd.DataFrame(rows, columns=["variable", "match_rate", "n"]).sort_values("match_rate")
    pd.set_option("display.max_rows", None)
    print(f"\ncompared variables: {len(common_cols)}  (of {der2.shape[1]} derived, {ref2.shape[1]} reference)")
    print("\nPer-variable match rate (worst first):")
    print(res.assign(match_rate=lambda d: (d.match_rate * 100).round(1)).to_string(index=False))
    overall = total_match / total_cells if total_cells else 0
    print(f"\nOVERALL cell match across compared variables: {overall*100:.1f}%  ({int(total_match)}/{total_cells})")
    res.to_csv(OUT / f"qc_{label.split()[0].lower()}.csv", index=False)
    return res, overall, common_subj


# ---------- ADSL ----------
ref_adsl = load_xpt(REF / "adsl.xpt")
der_adsl = pd.read_csv(OUT / "adsl_derived.csv")
der_adsl.columns = [c.strip().upper() for c in der_adsl.columns]
res_adsl, ov_adsl, _ = compare(ref_adsl, der_adsl, ["USUBJID"], "ADSL subject-level")

# subject subsetting accuracy
rset, dset = set(ref_adsl["USUBJID"]), set(der_adsl["USUBJID"])
print(f"\nADSL subject subsetting: reference={len(rset)} derived={len(dset)} "
      f"exact-match={'YES' if rset==dset else 'NO'} (overlap={len(rset & dset)})")

# ---------- ADAE ----------
ref_adae = load_xpt(REF / "adae.xpt")
der_adae = pd.read_csv(OUT / "adae_derived.csv")
der_adae.columns = [c.strip().upper() for c in der_adae.columns]
for d in (ref_adae, der_adae):
    d["AESEQ"] = pd.to_numeric(d["AESEQ"], errors="coerce")
res_adae, ov_adae, _ = compare(ref_adae, der_adae, ["USUBJID", "AESEQ"], "ADAE event-level")

# TRTEMFL spotlight (the centerpiece variable)
print("\n" + "-" * 72)
print("  TRTEMFL spotlight (the treatment-emergent flag)")
print("-" * 72)
m = ref_adae.merge(der_adae[["USUBJID", "AESEQ", "TRTEMFL"]], on=["USUBJID", "AESEQ"],
                   suffixes=("_ref", "_der"))
m["TRTEMFL_ref"] = m["TRTEMFL_ref"].fillna("").str.strip().str.upper()
m["TRTEMFL_der"] = m["TRTEMFL_der"].fillna("").astype(str).str.strip().str.upper().replace({"NAN": ""})
agree = (m["TRTEMFL_ref"] == m["TRTEMFL_der"]).mean()
print(f"rows compared: {len(m)}")
print(f"reference TRTEMFL=Y: {(m['TRTEMFL_ref']=='Y').sum()} | derived TRTEMFL=Y: {(m['TRTEMFL_der']=='Y').sum()}")
print(f"agreement: {agree*100:.1f}%  | disagreements: {(m['TRTEMFL_ref']!=m['TRTEMFL_der']).sum()}")
print(pd.crosstab(m["TRTEMFL_ref"].replace("", "(blank)"),
                  m["TRTEMFL_der"].replace("", "(blank)"),
                  rownames=["reference"], colnames=["derived"]))

print("\n" + "=" * 72)
print(f"HEADLINE  ADSL overall: {ov_adsl*100:.1f}%   ADAE overall: {ov_adae*100:.1f}%   "
      f"TRTEMFL agreement: {agree*100:.1f}%")
print("=" * 72)
