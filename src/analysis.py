"""VFD retrofit screening for groundwater wells from energy-audit metering data.

Steps: (1) data validation, (2) duty-factor profiling, (3) minimum-specific-energy speed
selection for storage-backed wells, (4) Monte Carlo over unknown hydraulic parameters.
"""
import re, sys, json, unicodedata
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = sys.argv[1]
D, F = f'{base}/data', f'{base}/fig'
rng = np.random.default_rng(2026)
MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
HOURS = np.array([31,29,31,30,31,30,31,31,30,31,30,31]) * 24.0   # 2024

def key(s):
    s = unicodedata.normalize('NFKD', str(s)).lower()
    s = re.sub(r'[^a-z0-9]', '', s)
    for a, b in [('kishlogi', ''), ('qishlogi', ''), ('mfy', '')]:
        s = s.replace(a, b)
    return s

# ---------- (1) data validation ----------
raw = pd.read_csv(f'{D}/wells_monthly_2024.csv')
qc = {'rows_in_table': len(raw)}
m = raw.drop_duplicates()
qc['exact_duplicate_rows'] = len(raw) - len(m)
r = pd.read_csv(f'{D}/wells_ratings.csv').dropna(subset=['pump_kva']).drop_duplicates('well')
m['k'], r['k'] = m.well.map(key), r.well.map(key)
df = m.merge(r[['k', 'pump_kva']], on='k', how='left')
qc['no_rating_match'] = int(df.pump_kva.isna().sum())
df = df.dropna(subset=['pump_kva'])
qc['zero_annual'] = int((df.total == 0).sum())
df = df[df.total > 0].copy()
E = df[MONTHS].to_numpy()
cf_raw = E / (df.pump_kva.to_numpy()[:, None] * HOURS)
df['max_monthly_cf'] = cf_raw.max(1)
over = df.max_monthly_cf > 1.0
qc['nameplate_exceeded'] = df.loc[over, ['well', 'pump_kva', 'total', 'max_monthly_cf']].round(2).to_dict('records')
qc['zero_months_share'] = float((E == 0).mean())
df = df[~over].copy()
E = df[MONTHS].to_numpy()
P = df.pump_kva.to_numpy()[:, None]
cf_m = E / (P * HOURS)
df['eflh'] = df.total / df.pump_kva
df['cf'] = df.eflh / HOURS.sum()
df['cv_month'] = E.std(axis=1) / E.mean(axis=1)
df['peak_to_mean'] = E.max(1) / E.mean(1)
qc['wells_analysed'] = int(len(df))

# ---------- (3) pump-system model ----------
# Normalised to the best-efficiency point (BEP): Q = H = n = 1.
# pump  : H = n^2 (1 + c) - c Q^2 ;  eta_p/eta_max = 2x - x^2, x = Q/n
# system: H = s + (1 - s) Q^2      ;  s = static share of head at nominal flow
def operating_point(n, s, c):
    Q2 = (n**2 * (1 + c) - s) / (1 + c - s)
    Q = np.sqrt(np.clip(Q2, 0, None))
    H = s + (1 - s) * Q**2
    x = np.where(n > 0, Q / n, 0)
    eta = np.clip(2 * x - x**2, 1e-3, 1)
    return Q, H, eta

N_GRID = np.linspace(0.5, 1.0, 101)

def best_speed(q_req, s, c, eta_vfd, mot_pl=0.03):
    """Minimum specific energy speed that still delivers mean flow q_req within the day.
    Returns (n_opt, e_ratio) where e_ratio = e(n_opt)/e_fixed_speed."""
    Q, H, eta = operating_point(N_GRID, s, c)
    eta_m = 1 - mot_pl * (1 - N_GRID)
    e = H / (eta * eta_m * eta_vfd)
    e = np.where(Q[None, :] >= np.asarray(q_req)[..., None], e, np.inf) if np.ndim(q_req) else np.where(Q >= q_req, e, np.inf)
    i = np.argmin(e, axis=-1)
    return N_GRID[i], np.take_along_axis(e, i[..., None], -1)[..., 0] if np.ndim(q_req) else e[i]

def well_saving(cfm, s, c, ev):
    """Energy-weighted annual saving for each well (rows) under one parameter draw."""
    q_req = np.clip(cfm, 0, 1)     # mean flow needed ~ duty factor of fixed-speed pump
    _, ratio = best_speed(q_req, s, c, ev)
    w = np.where(cfm > 0, cfm * HOURS, 0)
    return 1 - (w * ratio).sum(1) / w.sum(1)

# ---------- (4) Monte Carlo ----------
NMC = 4000
S = rng.uniform(0.55, 0.95, NMC)   # lift-dominated deep wells (well depth 50-250 m)
C = rng.uniform(0.3, 0.9, NMC)
EV = rng.uniform(0.95, 0.98, NMC)
sav = np.stack([well_saving(cf_m, S[j], C[j], EV[j]) for j in range(NMC)], 1)
df['sav_p05'], df['sav_p50'], df['sav_p95'] = np.percentile(sav, [5, 50, 95], axis=1)
fleet = (sav * df.total.to_numpy()[:, None]).sum(0) / df.total.sum()

# variance-based importance (squared rank correlation with fleet saving)
imp = {n: float(pd.Series(v).rank().corr(pd.Series(fleet).rank())**2) for n, v in [('s', S), ('c', C), ('eta_vfd', EV)]}

# deterministic sweep for figure: saving vs s, three c values, unconstrained duty
s_grid = np.linspace(0.0, 0.95, 96)
sweep = {c: [1 - best_speed(0.0, s, c, 0.97)[1] for s in s_grid] for c in (0.3, 0.6, 0.9)}
nopt = {c: [best_speed(0.0, s, c, 0.97)[0] for s in s_grid] for c in (0.3, 0.6, 0.9)}
s_breakeven = {c: float(s_grid[np.argmax(np.array(v) <= 0.005)]) for c, v in sweep.items()}

audit_sav = 1 - 0.7 / 0.98      # audit section 9.2.1 assumption
df = df.sort_values('total', ascending=False)
df['code'] = [f'W{i:02d}' for i in range(1, len(df) + 1)]          # anonymised well codes
df[['code', 'well']].to_csv(f'{D}/well_codes_PRIVATE.csv', index=False)
df.drop(columns='k').to_csv(f'{D}/well_metrics.csv', index=False)

summary = {
    'qc': qc,
    'fleet_energy_kwh': float(df.total.sum()),
    'cf_median': float(df.cf.median()), 'cf_q1': float(df.cf.quantile(.25)), 'cf_q3': float(df.cf.quantile(.75)),
    'cf_max': float(df.cf.max()), 'cf_share_below_0.3': float((df.cf < 0.3).mean()),
    'cv_median': float(df.cv_month.median()), 'peak_to_mean_median': float(df.peak_to_mean.median()),
    'fleet_saving_p05_p50_p95': [float(x) for x in np.percentile(fleet, [5, 50, 95])],
    'fleet_saving_mean': float(fleet.mean()),
    'prob_fleet_saving_below_10pct': float((fleet < 0.10).mean()),
    'prob_fleet_saving_negative': float((fleet < 0).mean()),
    'audit_assumed_saving': audit_sav,
    'importance_rank_corr2': imp,
    's_breakeven': s_breakeven,
    'sweep_at_s0': {c: float(v[0]) for c, v in sweep.items()},
    'sweep_at_s0.5': {c: float(np.interp(0.5, s_grid, v)) for c, v in sweep.items()},
    'sweep_at_s0.8': {c: float(np.interp(0.8, s_grid, v)) for c, v in sweep.items()},
    'nopt_at_s0.8': {c: float(np.interp(0.8, s_grid, v)) for c, v in nopt.items()},
}
json.dump(summary, open(f'{D}/summary.json', 'w'), indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
print(df[['well','pump_kva','total','eflh','cf','cv_month','sav_p05','sav_p50','sav_p95']].head(12).round(3).to_string())

# ---------- figures ----------
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8, 'axes.linewidth': .6,
                     'savefig.dpi': 300, 'lines.linewidth': 1})
cm = 1 / 2.54

fig, ax = plt.subplots(2, 1, figsize=(7.5 * cm, 9.6 * cm))
ax[0].hist(df.cf, bins=np.arange(0, 0.75, 0.05), color='#4a6fa5', edgecolor='white', lw=.5)
ax[0].axvline(0.7, ls='--', c='#c0392b', lw=.8)
ax[0].text(0.69, ax[0].get_ylim()[1] * .9, 'load assumed\nin the audit', color='#c0392b', fontsize=7, ha='right', va='top')
ax[0].set_xlabel('Annual duty factor, –'); ax[0].set_ylabel('Number of wells'); ax[0].set_title('(a)', loc='left', fontsize=8)
for _, row in df.head(4).iterrows():
    ax[1].plot(range(12), row[MONTHS].to_numpy() / (row.pump_kva * HOURS), marker='o', ms=2.5, lw=.8, label=f"{row.code} ({row.pump_kva:g} kW)")
ax[1].set_xticks(range(12)); ax[1].set_xticklabels([x[0] for x in MONTHS])
ax[1].set_ylabel('Monthly duty factor, –'); ax[1].legend(fontsize=6, frameon=False); ax[1].set_title('(b)', loc='left', fontsize=8)
fig.tight_layout(); fig.savefig(f'{F}/fig1_duty.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5 * cm, 5.6 * cm))
for c, v in sweep.items():
    ax.plot(s_grid, np.array(v) * 100, label=f'c = {c}')
ax.axhline(audit_sav * 100, ls='--', c='#c0392b', lw=.8); ax.axhline(0, c='k', lw=.4)
ax.text(0.94, audit_sav * 100 + 1.2, 'audit assumption (28.6 %)', color='#c0392b', fontsize=7, ha='right')
ax.axvspan(0.55, 0.95, color='grey', alpha=.12); ax.text(0.57, -5, 'deep-well range', fontsize=7)
ax.set_xlabel('Static head share s, –'); ax.set_ylabel('Max. energy saving, %'); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f'{F}/fig2_sensitivity.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5 * cm, 5.2 * cm))
ax.hist(fleet * 100, bins=40, color='#4a6fa5', edgecolor='white', lw=.3)
ax.axvline(audit_sav * 100, ls='--', c='#c0392b', lw=.8)
ax.text(audit_sav * 100 - 0.5, ax.get_ylim()[1] * .9, 'audit\nassumption', color='#c0392b', fontsize=7, ha='right', va='top')
for p in np.percentile(fleet, [5, 50, 95]):
    ax.axvline(p * 100, c='k', lw=.5, ls=':')
ax.set_xlabel('Fleet-level annual energy saving, %'); ax.set_ylabel('Monte Carlo draws')
fig.tight_layout(); fig.savefig(f'{F}/fig3_mc.png'); plt.close(fig)

# method flowchart
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(7.5 * cm, 7.2 * cm)); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
steps = ['Audit metering data: monthly kWh per well (2024),\nnameplate pump power',
         'Validation: duplicates, name matching,\nzero records, energy > nameplate limit',
         'Duty factor per well and month, Eq. (1)',
         'Pump-system model and minimum specific\nenergy speed selection, Eqs. (2)–(6)',
         'Monte Carlo over unknown s, c, drive efficiency\n(4000 draws)',
         'Saving distribution, ranking, payback']
ys = np.linspace(9.1, 0.9, len(steps))
for i, (y, t) in enumerate(zip(ys, steps)):
    ax.add_patch(FancyBboxPatch((0.4, y - 0.62), 9.2, 1.24, boxstyle='round,pad=0.05', fc='#e8eef6' if i % 2 == 0 else '#f6f6f6', ec='#4a6fa5', lw=.6))
    ax.text(5, y, t, ha='center', va='center', fontsize=6.8)
    if i < len(steps) - 1:
        ax.annotate('', xy=(5, ys[i + 1] + 0.66), xytext=(5, y - 0.66), arrowprops=dict(arrowstyle='->', lw=.7))
fig.tight_layout(pad=0.1); fig.savefig(f'{F}/fig0_method.png'); plt.close(fig)
