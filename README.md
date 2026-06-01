# Clinical ADaM Derivation: AI-Assisted, Independently Validated

A proof of concept that uses an AI agent workflow to derive CDISC ADaM analysis
datasets from SDTM, then scores them against the public FDA R Consortium pilot
reference, the way independent double-programming QC works in a real submission.

**The question it answers:** how much of clinical statistical programming can AI
actually do today, and where does it still need a human expert?

## TL;DR results

Input: CDISCPILOT01 (Xanomeline, Alzheimer's) SDTM. Two AI agents wrote the
derivations from SDTM and standard CDISC conventions, **with the reference answer
key hidden from them**. An independent script then diffed the output against the
reference, cell by cell.

| Dataset | Cell-level match vs reference | Note |
|---|---|---|
| ADSL (subject level) | **84.5%** (7301/8636) | analysis subsetting exact: 254/254 |
| ADAE (event level) | **95.4%** (29542/30966) | |
| TRTEMFL (treatment-emergent flag) | **100%** (1191/1191) | the flag everyone worries about |

The screen-failure exclusion (306 SDTM subjects down to the 254-subject analysis
set) was inferred correctly with no answer key. Treatment, population flags,
dates, durations, MedDRA terms, and severity matched at or near 100%.

## Where AI did well, and where it did not

AI nailed the mechanical, standard CDISC work: arm and treatment variables,
population flags (SAFFL, ITTFL), SAS numeric dates, study days, durations,
demographic mappings, MedDRA coding, and the treatment-emergent flag.

The misses cluster in two places, and the split is the whole point.

1. **Representation conventions (right science, wrong format).** Death flag
   written as `N` where the reference leaves it blank; duration unit `DAYS` vs
   `DAY`; baseline height and weight rounded to two decimals vs one. Quick fixes,
   but a QC flags every one.
2. **Study-specific derivation conventions (the dangerous kind).** The age-group
   cutpoints: the reference uses three bands (`<65`, `65-80`, `>80`); the AI chose
   a plausible, well-documented four-band split (`<65`, `65-<75`, `75-<85`,
   `>=85`) and was wrong for this study, dropping AGEGR1 to a 13% match.
   Disposition-flag mapping diverged similarly.

In this same run, the two independent AI agents even disagreed **with each other**
on the age grouping (one used three bands, one used four): the multi-programmer
inconsistency problem in miniature.

## The honest lesson

Every wrong value above was produced confidently, with a reasonable written
justification. The four-band age split reads as completely sensible. The only
reason we know it is wrong is that this exercise has an answer key.

A real study has no answer key. That is the entire reason the role exists: a human
who knows the protocol and the statistical analysis plan, plus an independent
second program, are what catch the study-specific 5 to 15 percent that AI gets
confidently wrong. AI moves the heavy, mechanical 85 to 95 percent. The expert and
the QC own the rest.

So this is not "AI replaces the programmer." It is "AI does the bulk, a human and
an independent check own the conventions and the sign-off." That is the workflow
this repo demonstrates end to end.

## How it works

1. `src/fetch_data.sh` pulls the public CDISC pilot SDTM (phuse-org/phuse-scripts)
   and the reference ADaM (RConsortium/submissions-pilot1).
2. `src/derive_adsl.py` and `src/derive_adae.py` derive the analysis datasets from
   SDTM. In this run each was written by a separate AI agent that never saw the
   reference.
3. `src/qc_diff.py` is the independent QC: it diffs the derived datasets against
   the reference cell by cell and writes per-variable match rates to `outputs/`.

## Reproduce

```bash
pip install -r requirements.txt
bash src/fetch_data.sh            # needs GitHub CLI (gh) authenticated
python3 src/derive_adsl.py
python3 src/derive_adae.py
python3 src/qc_diff.py
```

## Honest caveats

This is a proof of concept on public data, not a validated GxP pipeline. It does
not implement define.xml, full ADaM metadata, or 21 CFR Part 11 controls. The
residual mismatches are exactly the parts that require the study SAP and human
review. That is the point, not a bug.

Data: CDISC SDTM/ADaM Pilot Project (CDISCPILOT01), via
[phuse-org/phuse-scripts](https://github.com/phuse-org/phuse-scripts) and
[RConsortium/submissions-pilot1](https://github.com/RConsortium/submissions-pilot1).
Both public.
