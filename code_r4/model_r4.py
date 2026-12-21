"""Round-4 VFD screening model for ICAIIT paper 21. Runs from the published files only.
Usage: python model_r4.py <data_dir> <out_dir> [N_mc] [N_sobol]

A well is described by a borehole (static level, drawdown per unit flow, setting depth), a complete catalogue pump whose motor
has the recorded nameplate power (dimensional head and efficiency curves, nominal flow, motor efficiency) and a delivery type.
The fixed-speed duty point is the intersection of the catalogue curve and the system curve. No normalised curve is used.
"""
import sys, os, json
import numpy as np, pandas as pd
HW = 1.852
HOURS = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) * 24.0
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
TARIFF, DRIVE_COST = 900.0, 10e6
D_RISER, D_DEL, MINOR = 0.060, 0.050, 1.10
L_HOR, L_VERT = 25.04, 28.24
N_GRID = np.linspace(0.5, 1.0, 51)
N_MIN_MFR, Q_MIN_MFR = 0.9, 0.8          # manufacturer: at least 45 Hz and at least 80 % of nominal flow
P_MAX = 1.2                              # largest accepted electrical input / rated output
QT = np.linspace(0, 30, 3001)            # tabulation of the pump curves, m3/h

def load(data):
    cur = pd.read_csv(f'{data}/pump_curves_catalogue.csv')
    pumps = {}
    for k, g in cur.groupby('pump', sort=False):
        q, h, e = g.Q_m3h.to_numpy(float), g.H_m.to_numpy(float), g.eta_pump_percent.to_numpy(float) / 100
        qm = q[-1]
        H = np.where(QT <= qm, np.interp(QT, q, h), h[-1] + (h[-1] - h[-2]) / (q[-1] - q[-2]) * (QT - qm))
        E = np.where(QT <= qm, np.interp(QT, q, e), np.maximum(e[-1] + (e[-1] - e[-2]) / (q[-1] - q[-2]) * (QT - qm), 0.05))
        pumps[k] = dict(name=k, kW=float(g.motor_kW.iloc[0]), em=float(g.motor_efficiency.iloc[0]), Qn=float(g.Q_nominal_m3h.iloc[0]),
                        Qmax=qm, H=H, E=np.maximum(E, 0.02))
    m = pd.read_csv(f'{data}/wells_monthly_2024_anonymised.csv')
    ln = pd.read_csv(f'{data}/model_inputs_linked_wells.csv')
    pool = pd.read_csv(f'{data}/passport_pool_equipped.csv')[['hs', 'hd', 'Q_test', 'setting_depth']].to_numpy(float)
    wells = []
    for r in m.itertuples():
        g = ln[(ln.code == r.code) & (ln.linked == 1)]
        fit = [p for p in pumps.values() if abs(p['kW'] - r.nameplate_kW) < 1e-6]
        wells.append(dict(code=r.code, kW=float(r.nameplate_kW), E=np.array([getattr(r, x) for x in MONTHS], float), total=float(r.annual_kWh),
                          linked=len(g) > 0, bore=g[['hs', 'hd', 'Q_test', 'setting_depth']].to_numpy(float) if len(g) else pool, pumps=fit))
    return m, wells, pumps

def look(tab, q):                         # linear lookup in a table on QT
    x = np.clip(q, 0, 29.9999) * 100.0
    i = x.astype(np.int64); return tab[i] + (x - i) * (tab[i + 1] - tab[i])

def fric(q_m3h, zp, C, tower):
    """Hazen-Williams head of riser and delivery pipe at flow q, metres."""
    k = 10.67 / C**HW * (zp / D_RISER**4.87 + (L_HOR + (L_VERT if tower else 0.0)) / D_DEL**4.87) * MINOR
    return k * (np.maximum(q_m3h, 0) / 3600)**HW

def solve(p, n, b, z, C, kap, tower):
    """Flow (m3/h), system head and pump efficiency at relative speed n (affinity laws)."""
    hs, dd = b[..., 0], (b[..., 1] - b[..., 0]) / (b[..., 2] * 3.6)      # drawdown per m3/h (test discharge in l/s)
    g = lambda q: kap * n**2 * look(p['H'], q / n) - (hs + z + dd * q + fric(q, b[..., 3], C, tower))
    lo, hi = np.zeros(np.broadcast(n, z).shape), np.full(np.broadcast(n, z).shape, 29.0)
    ok = g(np.zeros_like(lo)) > 0
    for _ in range(26):
        mid = 0.5 * (lo + hi); s = g(mid) > 0
        lo = np.where(s, mid, lo); hi = np.where(s, hi, mid)
    q = np.where(ok, 0.5 * (lo + hi), 0.0)
    return q, hs + z + dd * q + fric(q, b[..., 3], C, tower), look(p['E'], q / n)

def well_eval(w, u_b, u_p, z, C, kap, ed, tower=True, force=None):
    """Vectorised over samples. Returns dict with savings within the limits (sL) and without (sU), duty data and flags."""
    N = len(z); idx = np.minimum((u_b * len(w['bore'])).astype(int), len(w['bore']) - 1); b = w['bore'][idx]
    ps = [p for p in w['pumps'] if force is None or p['name'] in force] or w['pumps']
    nb = len(w['bore']); q1, h1, e1 = (np.zeros((len(ps), N)) for _ in range(3)); ch = np.full(N, -1); todo = np.arange(N)
    kw = np.minimum((u_p * len(ps)).astype(int), len(ps) - 1); first = None
    for step in range(nb):                    # next borehole of the population if no pump is eligible in the drawn one
        if not len(todo): break
        b_ = w['bore'][(idx[todo] + step) % nb]; ok, tmp = [], []
        for p in ps:
            q, h, e = solve(p, np.ones(len(todo)), b_, z[todo], C[todo], kap[todo], tower)
            r = 9.81 * q / 3600 * h / (e * kap[todo] * p['em']) / w['kW']
            ok.append((q >= Q_MIN_MFR * p['Qn']) & (q <= p['Qmax']) & (r <= P_MAX)); tmp.append((q, h, e))
        ok = np.array(ok); K = kw[todo]
        c_ = np.where(ok[K, np.arange(len(todo))], K, np.where(ok.any(0), ok.argmax(0), -1))
        if first is None: first = ok
        good = c_ >= 0; g_ = todo[good]; ch[g_] = c_[good]; b[g_] = b_[good]
        for j in range(len(ps)):
            q1[j, g_], h1[j, g_], e1[j, g_] = (x[good] for x in tmp[j])
        todo = todo[~good]
    ok = first                                # eligibility in the borehole drawn first
    n_left = len(todo)
    out = {x: np.full(N, np.nan) for x in ('sL', 'sU', 'q0', 'x0', 'r', 'share', 'nL', 'over', 'ext', 'pump')}
    out['ok_each'] = ok; out['none'] = ch < 0
    act = w['E'] > 0; wt = w['E'][act] / w['E'].sum(); phi = w['E'][act] / (w['kW'] * HOURS[act])
    for j, p in enumerate(ps):
        s = np.where(ch == j)[0]
        if not len(s): continue
        q0, h0, e0 = q1[j, s], h1[j, s], e1[j, s]
        r = 9.81 * q0 / 3600 * h0 / (e0 * kap[s] * p['em']) / w['kW']
        q, h, e = solve(p, N_GRID[None, :], b[s][:, None, :], z[s][:, None], C[s][:, None], kap[s][:, None], tower)
        spec = np.where(q > 0, h / (e * (1 - 0.03 * (1 - N_GRID)) * ed[s][:, None]), np.inf) / (h0 / e0)[:, None]
        lim = (N_GRID >= N_MIN_MFR - 1e-9) & (q >= Q_MIN_MFR * p['Qn'] - 1e-9)
        tau = phi[None, :] / r[:, None]                                    # running-time share at fixed speed
        need = np.minimum(tau, 1.0)[:, :, None] * q0[:, None, None]
        full = np.arange(len(N_GRID)) == len(N_GRID) - 1
        feas = (q[:, None, :] >= need) | full
        su = np.where(feas, spec[:, None, :], np.inf); sl = np.where(feas & (lim[:, None, :] | full), spec[:, None, :], np.inf)
        out['sU'][s] = 1 - (su.min(2) * wt).sum(1); out['sL'][s] = 1 - (sl.min(2) * wt).sum(1)
        out['nL'][s] = (N_GRID[sl.argmin(2)] * wt).sum(1)
        out['x0'][s] = q0 / QT[p['E'].argmax()]                            # duty flow / best-efficiency flow
        out['q0'][s], out['r'][s] = q0, r; out['share'][s] = (b[s, 0] + z[s]) / h0
        out['over'][s] = (tau > 1).mean(1); out['ext'][s] = q0 > p['Qmax']; out['pump'][s] = j
    return out
