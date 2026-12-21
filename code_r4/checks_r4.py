"""Additional checks for the round-4 paper: other 5.5 kW catalogue units, independent wells, full-operation share.
Usage: python checks_r4.py <data_dir> <out_dir>      (needs fleet.npz written by analysis_r4.py; writes checks.json)"""
import sys, json
from model_r4 import *
DATA, OUT = sys.argv[1], sys.argv[2]
_, WELLS, _ = load(DATA); X = np.load(f'{OUT}/fleet.npz')['X']; GOLD = 0.6180339887
EL = [(i, w) for i, w in enumerate(WELLS) if w['code'] not in ('W22', 'W30')]      # the 31 modelled wells
def fleet(X, wells=EL, own=None):
    """Fleet savings; own = separate input samples per well (the pump series stays common)."""
    A, B, D, over, act, neg = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X)), 0., 0, []
    for i, w in wells:
        r = []
        for s in range(0, len(X), 500):
            x = X[s:s + 500] if own is None else own[i][s:s + 500]
            r.append(well_eval(w, (x[:, 4] + GOLD * (i + 1)) % 1.0, X[s:s + 500, 5], x[:, 0], x[:, 1], x[:, 2], x[:, 3]))
        L, U, o = (np.concatenate([q[k] for q in r]) for k in ('sL', 'sU', 'over')); ok = np.isfinite(L); n = int((w['E'] > 0).sum())
        A[ok] += w['total'] * L[ok]; B[ok] += w['total'] * U[ok]; D[ok] += w['total']; over += np.nanmean(o) * n; act += n; neg.append((w['code'], float(np.nanpercentile(L, 5))))
    q = lambda v: np.percentile(v, [5, 50, 95]).tolist()
    return dict(L=q(A / D), U=q(B / D), over_share=over / act, wells_neg_p05=sum(v < 0 for _, v in neg), lowest_p05=min(neg, key=lambda t: t[1]), energy_share=float((D / sum(w['total'] for _, w in wells)).mean()))
S = dict(base=fleet(X))
for tag, u in (('610', 0.0), ('616', 0.999)): Y = X.copy(); Y[:, 5] = u; S['series_' + tag] = fleet(Y)
rng = np.random.default_rng(7); LO = np.array([28.24, 80, .90, .95, 0, 0]); HI = np.array([30.24, 130, 1.00, .98, 1, 1])
S['independent_wells'] = fleet(X, own=[LO + rng.random((len(X), 6)) * (HI - LO) for _ in WELLS])
S['other_units'] = {}                     # head curve scaled by the ratio of nominal heads, same efficiency curve
for a in (100, 110, 120):
    for b in (75, 80):
        if (a, b) == (110, 75): continue
        W = [(i, dict(w, pumps=[dict(p, H=p['H'] * f) for p, f in zip(w['pumps'], (a / 110, b / 75))]) if len(w['pumps']) == 2 else w) for i, w in EL]
        S['other_units'][f'6-10-{a} / 6-16-{b}'] = fleet(X, W)
json.dump(S, open(f'{OUT}/checks.json', 'w'), indent=1)
for k, v in list(S.items())[:4] + list(S['other_units'].items()): print(k, v)
