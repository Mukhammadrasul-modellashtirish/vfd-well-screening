# VFD Retrofit Screening for Groundwater Wells

Code accompanying the paper *"Data-Driven Screening of Variable Frequency Drive Retrofits for Rural Groundwater Wells Using Energy Audit Metering Data"* (submitted to the International Conference on Applied Innovations in IT, ICAIIT).

The method estimates the energy saving of variable frequency drive (VFD) retrofits from routine energy-audit metering data (monthly kWh per well and pump nameplate power). It has four steps:

1. **Data validation**: removes duplicate records, matches well names with the nameplate list, drops wells with zero consumption, and flags wells whose monthly energy exceeds the physical limit of the pump.
2. **Duty factor**: computes the duty factor φ = E / (P·T) for each well and month.
3. **Speed selection**: uses a normalised pump–system model (affinity laws, parabolic efficiency curve, static head share *s*) to choose the speed with minimum specific energy that still delivers the monthly volume.
4. **Monte Carlo analysis**: propagates the unknown parameters *s*, *c* and drive efficiency (4000 draws), with rank-correlation importance and payback estimates.

## Files

| File | Purpose |
|---|---|
| `src/parse_audit.py` | Extracts the monthly consumption tables from the audit report (plain-text export) into CSV |
| `src/parse_ratings.py` | Extracts the pump nameplate table into CSV |
| `src/analysis.py` | Validation, pump–system model, Monte Carlo analysis and figures |
| `src/numbers.py` | Headline figures and payback calculation used in the paper |

## Usage

```bash
pip install -r requirements.txt
python src/parse_audit.py  report.txt  work/data
python src/parse_ratings.py report.txt work/data
python src/analysis.py work          # expects work/data/*.csv, writes work/fig/*.png
python src/numbers.py work
```

Input CSV formats:

- `wells_monthly_2024.csv`: `well, Jan, …, Dec, total` (kWh)
- `wells_ratings.csv`: `no, well, tp_kva, pump_kva`

## Data availability

The metering data belong to the water utility and are not published. Wells are identified in the paper only by anonymised codes (W01–W40). The data can be made available by the corresponding author on reasonable request with the permission of the utility.

## License

MIT, see `LICENSE`.
