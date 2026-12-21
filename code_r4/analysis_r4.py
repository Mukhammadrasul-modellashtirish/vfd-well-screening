"""Round-4 analysis for ICAIIT paper 21: Monte Carlo, Sobol indices, economics, controller simulation.
Usage: python analysis_r4.py <data_dir> <out_dir> [N_mc=4000] [N_sobol=4096]      (only the published files are read)"""
import sys, os, json, time
import numpy as np, pandas as pd
from model_r4 import *
SEED = 2026
DATA, OUT = sys.argv[1], sys.argv[2]
NMC = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
NS = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
m, WELLS, PUMPS = load(DATA)
NAMES = ['delivery head z', 'Hazen-Williams C', 'head factor kappa', 'drive efficiency', 'borehole', 'pump series']
LO = np.array([28.24, 80, 0.90, 0.95, 0, 0]); HI = np.array([30.24, 130, 1.00, 0.98, 1, 1])
NET = (15.0, 25.0)
K = len(NAMES); GOLD = 0.6180339887
sample = lambda n: LO + rng.random((n, K)) * (HI - LO)

def evaluate(X, wells, tower=True, keep=False):
    """Fleet savings (within limits, without) for every row of X; the same wells form the energy and the investment."""
    A, B, D, U, V = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X)), []
    for i, w in wells:
        parts = []
        for s in range(0, len(X), 500):
            x = X[s:s + 500]
            parts.append(well_eval(w, (x[:, 4] + GOLD * (i + 1)) % 1.0, x[:, 5], x[:, 0], x[:, 1], x[:, 2], x[:, 3], tower))
        o = {k: np.concatenate([p[k] for p in parts], axis=-1) for k in parts[0]}
        good = np.isfinite(o['sL'])
        A[good] += w['total'] * o['sL'][good]; B[good] += w['total'] * o['sU'][good]; D[good] += w['total']; U[good] += 1
        if keep: V.append(o)
    return A / D, B / D, D, U, V

# modelled wells: a catalogue unit with the nameplate rating exists and is eligible in at least one borehole
probe = sample(200); ELIG, EXCL = [], []
for i, w in enumerate(WELLS):
    if not w['pumps']: EXCL.append((w['code'], w['kW'], w['total'], 'no catalogue unit with this motor rating')); continue
    o = well_eval(w, probe[:, 4], probe[:, 5], probe[:, 0], probe[:, 1], probe[:, 2], probe[:, 3])
    if o['none'].all(): EXCL.append((w['code'], w['kW'], w['total'], 'catalogue unit cannot lift from the linked borehole'))
    else: ELIG.append((i, w))
E_M = sum(w['total'] for _, w in ELIG); N_M = len(ELIG)
print('modelled', N_M, E_M, EXCL, flush=True)
q3 = lambda v, q=(5, 50, 95): [float(x) for x in np.nanpercentile(v, q)]
def eco(s, E=E_M, n=N_M):
    kwh = s * E; return dict(saving=float(s), kwh=float(kwh), payback=float(n * DRIVE_COST / (kwh * TARIFF)) if kwh > 0 else None)

t0 = time.time()
X = sample(NMC); fL, fU, D, U, V = evaluate(X, ELIG, keep=True)
S = dict(seed=SEED, n_mc=NMC, n_model=N_M, energy_model=E_M, excluded=EXCL, n_wells=len(m), energy=float(m.annual_kWh.sum()),
         energy_min=float(D.min()), wells_min=int(U.min()))
S['fleet_L'], S['fleet_U'] = q3(fL), q3(fU); S['neg_L'], S['neg_U'] = float((fL < 0).mean()), float((fU < 0).mean())
S['eco_L'] = [eco(v) for v in S['fleet_L']]; S['eco_U'] = [eco(v) for v in S['fleet_U']]
Xn = X.copy(); Xn[:, 0] = NET[0] + (X[:, 0] - LO[0]) / (HI[0] - LO[0]) * (NET[1] - NET[0])
nL, nU, nD, nC, VN = evaluate(Xn, ELIG, tower=False, keep=True)
S['net_L'], S['net_U'] = q3(nL), q3(nU); S['net_energy_share'] = float(nD.mean() / E_M); S['net_wells_mean'] = float(nC.mean())
S['net_payback_L'] = float(np.median(nC * DRIVE_COST / (nL * nD * TARIFF)))
for tag, u in (('610', 0.0), ('616', 0.999)):
    Y = X[:1500].copy(); Y[:, 5] = u; a, b, _, _, v = evaluate(Y, ELIG, keep=True); S['series_' + tag] = dict(L=q3(a), U=q3(b))
lk = [e for e in ELIG if e[1]['linked']]; ul = [e for e in ELIG if not e[1]['linked']]
S['n_linked'] = len(lk)
for tag, g in (('linked', lk), ('unlinked', ul)):
    a, b, *_ = evaluate(X[:1500], g); S[tag] = dict(L=q3(a), U=q3(b))
cat = lambda k: np.concatenate([o[k] for o in V])
S['share_q'], S['r_q'], S['q0_q'], S['x0_q'] = q3(cat('share')), q3(cat('r')), q3(cat('q0')), q3(cat('x0')); S['nL_q'] = q3(cat('nL'))
S['x0_corr'] = float(np.corrcoef(cat('x0'), cat('sL'))[0, 1]); S['s_corr'] = float(np.corrcoef(cat('share'), cat('sL'))[0, 1])
S['over_share'] = float(np.mean(cat('over'))); S['none_share'] = float(np.mean(cat('none')))
two = [o for (i, w), o in zip(ELIG, V) if len(w['pumps']) > 1]
S['elig_610'] = float(np.mean([o['ok_each'][0] for o in two])); S['elig_616'] = float(np.mean([o['ok_each'][1] for o in two]))
S['used_610'] = float(np.mean([o['pump'] == 0 for o in two]))
S['first_borehole_ineligible'] = float(np.mean([~o['ok_each'].any(0) for o in V]))
rows = []
for (i, w), o, on in zip(ELIG, V, VN):
    a, b = q3(o['sL']), q3(o['sU']); pb = lambda s: DRIVE_COST / (s * w['total'] * TARIFF) if s > 0 else np.inf
    fin = np.isfinite(on['sL'])
    rows.append(dict(code=w['code'], kW=w['kW'], E=w['total'], linked=w['linked'], s=float(np.median(o['share'])), q0=float(np.median(o['q0'])), x0=float(np.median(o['x0'])),
                     L05=a[0], L50=a[1], L95=a[2], U05=b[0], U50=b[1], U95=b[2], pbL50=pb(a[1]), pbL95=pb(a[2]), pbU50=pb(b[1]), pbU95=pb(b[2]),
                     net_L50=float(np.nanmedian(on['sL'])) if fin.mean() >= .5 else np.nan, net_ok=float(fin.mean()), over=float(np.mean(o['over']))))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/well_results.csv', index=False)
S['n_pb5'] = {k: int((R[k] < 5).sum()) for k in ('pbL50', 'pbL95', 'pbU50', 'pbU95')}
np.savez_compressed(f'{OUT}/fleet.npz', X=X, L=fL, U=fU, net_L=nL, net_U=nU)
print('MC', round(time.time() - t0), S['fleet_L'], S['fleet_U'], S['net_L'], S['net_U'], flush=True)

# Sobol indices: Saltelli 2010 (first order, centred output) and Jansen (total)
A, B = sample(NS), sample(NS); YA, YB = evaluate(A, ELIG)[:2], evaluate(B, ELIG)[:2]; YAB = []
for k in range(K):
    M = A.copy(); M[:, k] = B[:, k]; YAB.append(evaluate(M, ELIG)[:2]); print('sobol', k, round(time.time() - t0), flush=True)
def ind(c, ix):
    a, b = YA[c][ix], YB[c][ix]; mu, V_ = np.mean(np.r_[a, b]), np.var(np.r_[a, b])
    return np.array([[np.mean((b - mu) * (YAB[k][c][ix] - a)) / V_, 0.5 * np.mean((a - YAB[k][c][ix]) ** 2) / V_] for k in range(K)])
S['sobol'] = {}
for c, tag in ((0, 'L'), (1, 'U')):
    full = ind(c, np.arange(NS)); bt = np.array([ind(c, rng.integers(0, NS, NS)) for _ in range(500)])
    S['sobol'][tag] = dict(N=NS, S1=full[:, 0].tolist(), ST=full[:, 1].tolist(), S1_ci=np.percentile(bt[:, :, 0], [2.5, 97.5], axis=0).T.tolist(),
                           ST_ci=np.percentile(bt[:, :, 1], [2.5, 97.5], axis=0).T.tolist(),
                           conv={str(n): ind(c, np.arange(n)).tolist() for n in (NS // 4, NS // 2, NS)})
S['names'] = NAMES
json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1)
print('done', round(time.time() - t0))
