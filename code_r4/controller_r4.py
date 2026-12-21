"""Seven-day simulation of the tank controller. Usage: python controller_r4.py <data_dir> <out_dir> [well]"""
import sys, json, os
from model_r4 import *
DATA, OUT = sys.argv[1], sys.argv[2]; CODE = sys.argv[3] if len(sys.argv) > 3 else 'W09'
os.makedirs(OUT, exist_ok=True)
Z0, C0, KAP0, ED0, AREA, CAP = 29.24, 105.0, 0.95, 0.965, 7.07, 4.24
PROFILES = {'design': [.55, .45, .40, .40, .45, .70, 1.25, 1.60, 1.50, 1.20, 1.05, 1.00, 1.00, .95, .90, .95, 1.05, 1.30, 1.55, 1.73, 1.45, 1.10, .85, .65],
            'flat': [1.0] * 24,
            'two peaks': [.3, .3, .3, .3, .4, 1.0, 2.2, 2.2, 1.4, .8, .7, .7, .7, .7, .7, .8, 1.0, 1.6, 2.2, 2.2, 1.4, .8, .5, .4]}
m, WELLS, PUMPS = load(DATA); w = next(x for x in WELLS if x['code'] == CODE); b = w['bore'][0]
NN = np.linspace(0.5, 1, 501); one = np.ones(1)
def table(p):
    q, h, e = solve(p, NN, np.broadcast_to(b, (len(NN), 4)), np.full(len(NN), Z0), np.full(len(NN), C0), np.full(len(NN), KAP0), True)
    P = 9.81 * q / 3600 * h / (np.maximum(e, 1e-3) * KAP0 * p['em'] * (1 - 0.03 * (1 - NN)))       # kW, without the drive
    return q, h, P
def eligible(p):
    q, h, P = table(p); return q[-1] >= .8 * p['Qn'] and q[-1] <= p['Qmax'] and P[-1] / w['kW'] <= P_MAX
el = [p for p in w['pumps'] if eligible(p)]; p = el[-1]
q, h, P = table(p); Q0, P0 = q[-1], P[-1]
phi = w['E'] / (w['kW'] * HOURS); act = phi > 0
VDAY = float(np.mean(phi[act]) / (P0 / w['kW']) * Q0 * 24)
def simulate(kind, limits=False, gain=.08, restart=3.0, profile='design', vol=1.0, days=7):
    prof = np.array(PROFILES[profile]); prof = prof / prof.mean(); tgt = vol * VDAY / 24
    lim = (NN >= N_MIN_MFR - 1e-9) & (q >= Q_MIN_MFR * p['Qn']) if limits else q > 0
    sp = np.where(q > 0, P / np.maximum(q, 1e-9), np.inf); feas = lim & (q >= 1.2 * tgt); feas[-1] = True
    i_star = int(np.argmin(np.where(feas, sp, np.inf))); lowest = lim & (q >= .5 * tgt); lowest[-1] = True; i_min = int(np.argmax(lowest))
    L, on, st, E, Vin, Vd, Vu, run = 2.5, False, 0, 0., 0., 0., 0., 0; LL, NNt, ns, qs = [], [], [], []
    for k in range(days * 1440):
        d = tgt * prof[(k // 60) % 24] / 60
        if L >= 4.0: new = False
        elif L <= (1.0 if kind == 'fixed' else restart): new = True
        else: new = on
        st += new and not on; on = new; n = 0.0; Qi = 0.0
        if on:
            i = 500 if kind == 'fixed' or (L <= 1.0 and restart > 1.0) else int(np.clip(round((NN[i_star] + gain * (3.0 - L) - .5) * 1000), i_min, 500))
            n, Qi = NN[i], q[i] / 60; E += P[i] / (1 if kind == 'fixed' else ED0) / 60; run += 1; ns.append(n); qs.append(q[i])
        L += (Qi - d) / AREA; Vin += Qi; Vd += d
        if L < 0: Vu += -L * AREA; L = 0.
        LL.append(L); NNt.append(n)
        assert L <= CAP
    return dict(V_in=Vin, V_d=Vd, V_u=Vu, st0=2.5 * AREA, st1=L * AREA, run=run / 60 / days, starts=st / days, kwh=E, sec=E / Vin, n_min=min(ns), n_max=max(ns), n_star=float(NN[i_star]),
                q_min=min(qs), err=Vin - Vd + Vu - (L - 2.5) * AREA), np.array(LL), np.array(NNt)
CFG = {'fixed': dict(kind='fixed'), 'lim': dict(kind='vfd', limits=True), 'limW': dict(kind='vfd', limits=True, restart=1.0, gain=0.),
       'energy': dict(kind='vfd'), 'starts': dict(kind='vfd', gain=.15)}
S = dict(well=CODE, pump=p['name'], eligible=[x['name'] for x in el], Q0=float(Q0), H0=float(h[-1]), P0=float(P0), r=float(P0 / w['kW']), Qn=p['Qn'], s=float((b[0] + Z0) / h[-1]), Vday=VDAY,
         q09=float(q[400]), runs={}, variants={}); ser = {}
for k, c in CFG.items():
    S['runs'][k], L_, N_ = simulate(**c); ser[k + '_L'], ser[k + '_N'] = L_, N_
for k in CFG: S['runs'][k]['saving'] = 1 - S['runs'][k]['sec'] / S['runs']['fixed']['sec']
for pr in PROFILES:
    for v in (.75, 1., 1.25):
        r = {k: simulate(**c, profile=pr, vol=v)[0] for k, c in CFG.items()}
        S['variants'][f'{pr}|{v}'] = {k: dict(saving=1 - r[k]['sec'] / r['fixed']['sec'], starts=r[k]['starts'], unmet=r[k]['V_u']) for k in r}
json.dump(S, open(f'{OUT}/controller.json', 'w'), indent=1); np.savez_compressed(f'{OUT}/controller.npz', **ser)
if __name__ == '__main__':
    print({k: v for k, v in S.items() if k not in ('runs', 'variants')})
    for k, v in S['runs'].items(): print(k, {a: round(float(x), 3) for a, x in v.items()})
    for k, v in S['variants'].items(): print(k, {a: (round(100 * x['saving'], 1), round(x['starts'], 1), round(x['unmet'], 1)) for a, x in v.items()})
