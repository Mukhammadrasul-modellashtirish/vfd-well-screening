import sys, json, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = sys.argv[1]
D, F = f'{OUT}/data', f'{OUT}/fig'
import os; os.makedirs(F, exist_ok=True)
S = json.load(open(f'{D}/summary.json', encoding='utf-8'))
m = pd.read_csv(f'{D}/well_metrics_PRIVATE.csv')
fleet = np.load(f'{D}/fleet.npy')
sim = np.load(f'{D}/sim.npz')
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
HOURS = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) * 24.0
BLUE, ORANGE, AQUA, VIOLET, RED, GREY = '#257de0', '#f47230', '#00b894', '#6a4ce2', '#ec4647', '#666666'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8, 'axes.linewidth': .6, 'savefig.dpi': 600,
                     'lines.linewidth': 1, 'legend.frameon': False, 'axes.edgecolor': GREY})
cm = 1 / 2.54
def style(ax):
    ax.grid(True, color='#e6e6e6', lw=.5); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)

# Fig 1 duty
fig, ax = plt.subplots(2, 1, figsize=(8 * cm, 8.2 * cm))
style(ax[0]); style(ax[1])
ax[0].hist(m.cf, bins=np.arange(0, 0.75, 0.05), color=BLUE, edgecolor='white', lw=.6)
ax[0].axvline(0.7, ls='--', c=RED, lw=.8)
ax[0].text(0.68, ax[0].get_ylim()[1] * .92, 'load assumed\nin the audit', color=GREY, fontsize=7, ha='right', va='top')
ax[0].set_xlabel('Annual duty factor, –'); ax[0].set_ylabel('Number of wells'); ax[0].set_title('(a)', loc='left', fontsize=8)
cols = [BLUE, ORANGE, AQUA, VIOLET]
for (_, row), c in zip(m.head(4).iterrows(), cols):
    ax[1].plot(range(12), row[MONTHS].to_numpy(float) / (row.pump_kva * HOURS), marker='o', ms=2.5, lw=.9, c=c, label=f'{row.code}')
ax[1].set_xticks(range(12)); ax[1].set_xticklabels([x[0] for x in MONTHS])
ax[1].set_ylabel('Monthly duty factor, –'); ax[1].set_title('(b)', loc='left', fontsize=8)
ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.25)
ax[1].legend(fontsize=6.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=1.0)
fig.tight_layout(); fig.savefig(f'{F}/fig1_duty.png'); plt.close(fig)

# Fig 2 per-well static share vs saving
fig, ax = plt.subplots(figsize=(8 * cm, 6.2 * cm)); style(ax)
lk = m.n_passports > 0
for sel, mk, lab, fc in ((lk, 'o', 'linked to passports', BLUE), (~lk, 'o', 'passport population', 'white')):
    d = m[sel]
    ax.errorbar(d.s_p50, d.sav_p50 * 100, yerr=[(d.sav_p50 - d.sav_p05) * 100, (d.sav_p95 - d.sav_p50) * 100],
                fmt=mk, ms=4, mfc=fc, mec=BLUE, ecolor='#9dc8f7', elinewidth=.7, capsize=0, label=f'{lab}, n = {sel.sum()}')
ax.axhline(0, c=GREY, lw=.5)
ax.set_xlabel('Median effective static head share s, –'); ax.set_ylabel('Annual saving, %')
ax.legend(fontsize=6.5, loc='upper right')
fig.tight_layout(); fig.savefig(f'{F}/fig2_static.png'); plt.close(fig)

# Fig 3 MC + Sobol
fig, ax = plt.subplots(1, 2, figsize=(8 * cm, 5.0 * cm), gridspec_kw=dict(width_ratios=[1.25, 1]))
style(ax[0]); style(ax[1])
ax[0].hist(fleet * 100, bins=35, color=BLUE, edgecolor='white', lw=.3)
for p in np.percentile(fleet, [5, 50, 95]):
    ax[0].axvline(p * 100, c=GREY, lw=.6, ls=':')
ax[0].set_xlabel('Fleet saving, %'); ax[0].set_ylabel('Monte Carlo draws'); ax[0].set_title('(a)', loc='left', fontsize=8)
lab = {'delivery head z': 'z', 'Hazen-Williams C': 'C', 'delivery pipe length': 'L', 'delivery pipe diameter': 'D', 'pump curve c': 'c', 'drive efficiency': 'η$_d$', 'passport choice': 'pass.'}
keys = list(S['ST'].keys())
y = np.arange(len(keys))
ax[1].barh(y + .18, [max(S['S1'][k], 0) for k in keys], height=.34, color=BLUE, label='first order')
ax[1].barh(y - .18, [max(S['ST'][k], 0) for k in keys], height=.34, color=ORANGE, label='total', xerr=np.array([[max(S['ST'][k], 0) - max(S['ST_CI'][k][0], 0) for k in keys], [S['ST_CI'][k][1] - max(S['ST'][k], 0) for k in keys]]), error_kw=dict(lw=.6, ecolor=GREY))
ax[1].set_yticks(y); ax[1].set_yticklabels([lab[k] for k in keys]); ax[1].invert_yaxis()
ax[1].set_xlabel('Sobol index, –'); ax[1].set_xlim(0, 1); ax[1].set_title('(b)', loc='left', fontsize=8)
ax[1].legend(fontsize=6.3, loc='lower right')
fig.tight_layout(); fig.savefig(f'{F}/fig3_mc_sobol.png'); plt.close(fig)

# Fig 4 daily simulation, high-saving well, 48 h
tag = S['sim']['high_well']
t = sim[f'{tag}_fixed_t']; sel = t < 48
fig, ax = plt.subplots(2, 1, figsize=(8 * cm, 6.0 * cm), sharex=True)
style(ax[0]); style(ax[1])
for k, c, l in (('fixed', GREY, 'fixed speed, level switch'), ('vfdE', BLUE, 'VFD, energy priority'), ('vfdS', ORANGE, 'VFD, start priority')):
    ax[0].plot(t[sel], sim[f'{tag}_{k}_L'][sel], c=c, lw=.9, label=l)
    ax[1].plot(t[sel], sim[f'{tag}_{k}_N'][sel], c=c, lw=.9)
ax[0].set_ylabel('Tank level, m'); ax[0].set_ylim(0, 6.0)
ax[0].legend(fontsize=6.3, loc='upper center', ncol=2, columnspacing=.8, handlelength=1.4)
ax[1].set_ylabel('Relative speed n, –'); ax[1].set_xlabel('Time, h'); ax[1].set_xticks(range(0, 49, 6))
fig.tight_layout(); fig.savefig(f'{F}/fig4_plc.png'); plt.close(fig)
print('ok', tag)

