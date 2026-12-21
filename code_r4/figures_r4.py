"""Figures 1-4 of the round-4 paper. Usage: python figures_r4.py <data_dir> <out_dir>"""
import sys, json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, O = sys.argv[1], sys.argv[2]
S = json.load(open(f'{O}/summary.json')); CT = json.load(open(f'{O}/controller.json')); R = pd.read_csv(f'{O}/well_results.csv')
F = np.load(f'{O}/fleet.npz'); sim = np.load(f'{O}/controller.npz'); m = pd.read_csv(f'{D}/wells_monthly_2024_anonymised.csv')
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
HOURS = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) * 24.0
BLUE, ORANGE, AQUA, VIOLET, RED, GREY = '#257de0', '#f47230', '#00b894', '#6a4ce2', '#ec4647', '#666666'
plt.rcParams.update({'font.family': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8, 'axes.linewidth': .6, 'savefig.dpi': 600, 'lines.linewidth': 1, 'legend.frameon': False, 'axes.edgecolor': GREY})
cm = 1 / 2.54
def style(*axs):
    for ax in axs:
        ax.grid(True, color='#e6e6e6', lw=.5); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
def save(fig, n): fig.tight_layout(); fig.savefig(f'{O}/{n}.png'); plt.close(fig)
cf = m.annual_kWh / m.nameplate_kW / HOURS.sum()
fig, ax = plt.subplots(2, 1, figsize=(8 * cm, 7.6 * cm)); style(*ax)
ax[0].hist(cf, bins=np.arange(0, 0.75, 0.05), color=BLUE, edgecolor='white', lw=.6); ax[0].axvline(.7, ls='--', c=RED, lw=.8)
ax[0].text(.68, ax[0].get_ylim()[1] * .92, 'load assumed\nin the audit', color=GREY, fontsize=7, ha='right', va='top')
ax[0].set_xlabel('Annual duty factor, –'); ax[0].set_ylabel('Number of wells'); ax[0].set_title('(a)', loc='left', fontsize=8)
for (_, r), c in zip(m.head(4).iterrows(), [BLUE, ORANGE, AQUA, VIOLET]):
    ax[1].plot(range(12), r[MONTHS].to_numpy(float) / (r.nameplate_kW * HOURS), marker='o', ms=2.5, lw=.9, c=c, label=r.code)
ax[1].set_xticks(range(12)); ax[1].set_xticklabels([x[0] for x in MONTHS]); ax[1].set_ylabel('Monthly duty factor, –'); ax[1].set_title('(b)', loc='left', fontsize=8)
ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.25); ax[1].legend(fontsize=6.5, ncol=4, loc='upper center', handlelength=1.4, columnspacing=1.0); save(fig, 'fig1_duty')
fig, ax = plt.subplots(figsize=(8 * cm, 5.6 * cm)); style(ax)
for sel, lab, fc in ((R.linked, 'linked to passports', BLUE), (~R.linked, 'passport population', 'white')):
    d = R[sel]; ax.errorbar(d.x0, d.L50 * 100, yerr=[(d.L50 - d.L05) * 100, (d.L95 - d.L50) * 100], fmt='o', ms=4, mfc=fc, mec=BLUE, ecolor='#9dc8f7', elinewidth=.7, label=f'{lab}, n = {sel.sum()}')
ax.axhline(0, c=GREY, lw=.5); ax.set_xlabel('Fixed-speed flow / BEP flow, –'); ax.set_ylabel('Saving within limits, %'); ax.legend(fontsize=6.5, loc='lower right'); save(fig, 'fig2_wells')
fig, ax = plt.subplots(1, 2, figsize=(8 * cm, 5.0 * cm), gridspec_kw=dict(width_ratios=[1.2, 1])); style(*ax)
bins = np.linspace(min(F['L'].min(), F['U'].min()) * 100, max(F['L'].max(), F['U'].max()) * 100, 45)
ax[0].hist(F['L'] * 100, bins=bins, color=BLUE, alpha=.85, label='within limits'); ax[0].hist(F['U'] * 100, bins=bins, color=ORANGE, alpha=.6, label='without limits')
for v in (F['L'], F['U']): ax[0].axvline(np.median(v) * 100, c=GREY, lw=.7, ls=':')
ax[0].set_xlabel('Fleet saving, %'); ax[0].set_ylabel('Monte Carlo draws'); ax[0].set_title('(a)', loc='left', fontsize=8); ax[0].legend(fontsize=6.2, loc='upper right'); ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.4)
B = S['sobol']['L']; y = np.arange(6)
for dy, k, c, l in ((-.18, 'S1', BLUE, 'first order'), (.18, 'ST', ORANGE, 'total')):
    v = np.array(B[k]); ci = np.array(B[k + '_ci']); ax[1].barh(y + dy, np.maximum(v, 0), height=.34, color=c, label=l, xerr=[np.maximum(np.maximum(v, 0) - np.maximum(ci[:, 0], 0), 0), np.maximum(ci[:, 1] - np.maximum(v, 0), 0)], error_kw=dict(lw=.6, ecolor=GREY))
ax[1].set_yticks(y); ax[1].set_yticklabels(['z', 'C', 'κ', 'η$_d$', 'bore', 'pump']); ax[1].invert_yaxis(); ax[1].set_xlabel('Sobol index, –'); ax[1].set_xlim(0, 1); ax[1].set_title('(b)', loc='left', fontsize=8); ax[1].legend(fontsize=6.2, loc='best'); save(fig, 'fig3_mc_sobol')
t = np.arange(len(sim['fixed_L'])) / 60; sel = t < 48
fig, ax = plt.subplots(2, 1, figsize=(8 * cm, 6.0 * cm), sharex=True); style(*ax)
for k, c, l in (('fixed', GREY, 'level switch'), ('limW', BLUE, 'VFD within limits, setting B'), ('energy', ORANGE, 'VFD without limits')):
    ax[0].plot(t[sel], sim[k + '_L'][sel], c=c, lw=.9, label=l); ax[1].plot(t[sel], sim[k + '_N'][sel], c=c, lw=.9)
ax[0].set_ylabel('Tank level, m'); ax[0].set_ylim(0, 7.5); ax[0].set_yticks([0, 2, 4]); ax[0].legend(fontsize=6.3, loc='upper center', ncol=2, columnspacing=.8, handlelength=1.4)
ax[1].set_ylabel('Relative speed n, –'); ax[1].set_xlabel('Time, h'); ax[1].set_xticks(range(0, 49, 6)); save(fig, 'fig4_controller')
print('ok')
