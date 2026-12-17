# VFD Retrofit Screening for Groundwater Wells

Code and anonymised data accompanying the paper *"Computational Screening of Variable Frequency Drive Retrofits Using
Metered Groundwater Pumping Data and Monte Carlo Analysis"* (ICAIIT 2026, Vol. 15(2), paper 21, revised version).

The method estimates the energy saving of variable frequency drive (VFD) retrofits from data that a water utility
already holds: monthly kWh per well, pump nameplate power and borehole passports.

1. **Sequential validation** of the metering table: exact duplicates, names differing only in spacing, nameplate
   matching (exact, then fuzzy with a unique best candidate ≥ 0.85), ambiguous nameplates, zero consumption, and the
   physical limit φ = E / (P·T) ≤ 1 (tested also with 1.2).
2. **Per-well hydraulic parameters** from borehole passports (static and dynamic level, test discharge, pump model),
   linked through the settlement name; unlinked wells are drawn from the passport population.
3. **Normalised pump–system model** with a static, a linear drawdown and a quadratic friction term, and a
   minimum-specific-energy speed rule that still delivers each month's volume. The friction head is computed per
   well with Hazen–Williams for the riser (length = pump setting depth from the passport) and the delivery pipe of the
   typical scheme (25 m to a Rozhnovsky steel tower + 28.24 m up to the top inlet, DN50/DN65, C = 80–130); draws whose
   implied input power exceeds 1.2 × nameplate are discarded.
4. **Monte Carlo** (2000 draws) and **Sobol first-order and total indices** (Saltelli/Jansen estimators, 512 base samples).
5. **Daily simulation** of the speed rule as a tank-level controller (30 m³ tank, 1 min step, two settings).

## Files

| File | Purpose |
|---|---|
| `data/wells_monthly_2024_anonymised.csv` | Monthly kWh in 2024 and nameplate power of the 33 retained wells (codes W01–W33) |
| `data/validation_log.json` | Counts of every validation step (names withheld) |
| `data/model_inputs_linked_wells.csv` | Passport-derived inputs of the 17 linked wells (static/dynamic level, test discharge, pump Qn, Hn, setting depth), by code |
| `data/passport_pool_equipped.csv` | Same inputs for all equipped passports, from which unlinked wells are drawn (no names) |
| `src/analysis_rev.py` | Revised analysis: validation, passport linkage, model, Monte Carlo, Sobol, controller simulation |
| `src/figures_rev.py` | Figures of the revised paper |
| `src/analysis.py`, `src/numbers.py` | First submitted version (kept for traceability) |
| `src/parse_audit.py`, `src/parse_ratings.py` | Extraction of the audit tables into CSV |

## Usage

```bash
pip install -r requirements.txt
python src/analysis_rev.py <audit_csv_dir> <passports.csv> work
python src/figures_rev.py work
```

`<audit_csv_dir>` must contain `wells_monthly_2024.csv` (`well, Jan, …, Dec, total`) and `wells_ratings.csv`
(`no, well, tp_kva, pump_kva`). The passport table is semicolon separated, one row per passport
(`id; name; hs; hd; Q; s; …; pump; …`).

## Data availability

The anonymised monthly matrix is published here with the permission of the utility. Settlement names, the
original audit report and the borehole passports are not published; they can be requested from the corresponding
author and the utility.

## License

MIT, see `LICENSE`.

Manufacturer limits for ETsV units on a drive (at least 45 Hz and 80 % of nominal flow) are applied by setting the environment variable `MFR_LIMITS=1` before running `src/analysis_rev.py`; the pump efficiency curve is the ETsV6-16 catalogue curve (Livnynasos).
