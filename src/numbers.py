import sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
b = sys.argv[1]
raw = pd.read_csv(f'{b}/data/wells_monthly_2024.csv')
u = raw.drop_duplicates()
print('rows', len(raw), 'unique', len(u), 'unique names', u.well.nunique(), 'sum unique kWh', u.total.sum())
met = pd.read_csv(f'{b}/data/well_metrics.csv')
s = json.load(open(f'{b}/data/summary.json'))
exc = pd.DataFrame(s['qc']['nameplate_exceeded'])
print('analysed', len(met), 'kWh', met.total.sum(), '| exceeded', len(exc), 'kWh', exc.total.sum())
M = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
print('zero-month share analysed', (met[M] == 0).to_numpy().mean().round(3))
print('pump sizes analysed', met.pump_kva.value_counts().to_dict(), 'installed kW', met.pump_kva.sum())
print('eflh median', met.eflh.median().round(0), 'range', met.eflh.min().round(0), met.eflh.max().round(0))
f = s['fleet_saving_p05_p50_p95']; E = met.total.sum()
tariff, cost11 = 900, 10e6          # UZS/kWh and UZS per 11 kW drive (audit report, sec. 9.2.1)
for p, v in zip(['p05', 'p50', 'p95'], f):
    kwh = v * E
    print(p, round(v * 100, 1), '% ->', round(kwh), 'kWh/yr,', round(kwh * tariff / 1e6, 1), 'M UZS/yr')
capex = len(met) * cost11
print('capex M UZS', capex / 1e6, 'simple payback years at p50', round(capex / (f[1] * E * tariff), 1), 'at p95', round(capex / (f[2] * E * tariff), 1))
# per well best case
met['kwh_p95'] = met.sav_p95 * met.total
met['pb_p95'] = cost11 / (met.kwh_p95 * tariff)
print(met.sort_values('kwh_p95', ascending=False)[['code', 'pump_kva', 'total', 'cf', 'sav_p50', 'sav_p95', 'kwh_p95', 'pb_p95']].head(6).round(2).to_string())
print('wells with p95 payback < 5 y:', int((met.pb_p95 < 5).sum()))
print('audit claim 30x11kW -> 122400 kWh => per drive', 122400 / 30, 'kWh; vs median metered annual energy per analysed well', met.total.median())
