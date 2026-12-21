# VFD Retrofit Screening for Groundwater Wells

Code and anonymised data for the paper *"Computational Screening of Variable Frequency Drive Retrofits Using Metered
Groundwater Pumping Data and Monte Carlo Analysis"* (ICAIIT 2026, Vol. 15(2), paper 21, round-4 revision, release v1.4.1).

Tables 2 and 3 and Figures 1-4 are regenerated from the files in this repository only; no confidential file is needed.

## Run

```bash
pip install -r requirements.txt
python code_r4/analysis_r4.py data results 4000 8192     # Monte Carlo, Sobol indices, economics (about half an hour)
python code_r4/controller_r4.py data results             # seven-day controller simulation of W09
python code_r4/figures_r4.py data results                # Figures 1-4
python code_r4/checks_r4.py data results                 # other 5.5 kW units, independent wells, share of full operation
```

For a quick test use `python code_r4/analysis_r4.py data test 200 64`. The random seed is 2026.

## Files

| File | Content |
|---|---|
| `code_r4/model_r4.py` | Pump-system model: catalogue pump, borehole, pipe friction, duty point, speed selection |
| `code_r4/analysis_r4.py` | Fleet and per-well savings, network-fed case, Sobol indices, payback |
| `code_r4/controller_r4.py` | Tank-level controller with and without the manufacturer's limits |
| `code_r4/figures_r4.py` | Figures 1-4 |
| `code_r4/checks_r4.py` | Sensitivity to other 5.5 kW catalogue units and to independent wells; share of well-months at full operation |
| `data/wells_monthly_2024_anonymised.csv` | Monthly kWh in 2024 and nameplate power of the 33 retained wells |
| `data/model_inputs_linked_wells.csv` | Passport inputs of the linked wells: static and dynamic level (m), test discharge (l/s), setting depth (m) |
| `data/passport_pool_equipped.csv` | The same inputs for the passport population, without names |
| `data/pump_curves_catalogue.csv` | Head and efficiency curves of four ETsV 6 pumps, read by eye from the catalogue charts (about 1-2 m and 1 percentage point) |
| `data/validation_log.json` | Counts of each validation step (Table 1) |
| `results/` | Output of the run used in the paper |

## Method in short

1. Every well gets one complete catalogue pump whose motor has the recorded rating. For 5.5 kW these are ETsV 6-10-110 and
   ETsV 6-16-75, one unit of each series that prevails in the passports; which one is installed is unknown and is a sampled input.
   The catalogue lists further 5.5 kW units; `checks_r4.py` tests those of the same series by scaling the head curve.
2. The duty point is the intersection of the pump curve and the system curve. A pump is eligible if its duty flow lies between
   80 % of nominal flow and the end of the published curve and its electrical input is at most 1.2 times the rating.
3. The speed of lowest specific energy that delivers the monthly volume is chosen, within n >= 0.9 and 80 % of nominal flow
   (main case) or without these limits (comparison).
4. The energy, the saving and the number of drives refer to the same wells in every draw.

## Not reproducible from this repository

Table 1 (validation) needs the original audit table with settlement names, which is confidential; `validation_log.json` gives its
counts. No discharge pressure, flow or drive energy was measured, so the model has not been validated in the field.

## Older files

The current code is in `code_r4/` only.
`analysis_r3.py`, `figures_r3.py`, `thresh.py`, `analysis_rev.py`, `figures_rev.py`, `analysis.py`, `numbers.py` and the copies in the
repository root belong to earlier revisions. They are superseded and need confidential inputs. The round-3 controller simulation
also used a pump-curve coefficient of 0.6 outside the range stated in that version; its results should not be used.

## License

MIT, see `LICENSE`.