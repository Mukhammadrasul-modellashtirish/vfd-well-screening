"""Revised VFD retrofit screening (response to ICAIIT review, paper 21).

Changes against the first version:
  * validation is a sequential, non-overlapping flow; near-duplicate names (spacing/case) are merged,
    fuzzy matching recovers misspelled nameplate entries, ambiguous nameplate keys are excluded;
  * hydraulic parameters per well come from the borehole passports of the same utility
    (static and dynamic level, test discharge, installed pump model) instead of one common prior;
  * dimensional pump-system model with linear drawdown term; the fixed-speed operating point is
    computed, not assumed to be the best-efficiency point;
  * Sobol first-order and total indices (Saltelli/Jansen estimators) replace squared rank correlation;
  * daily simulation of the PLC speed rule with a tank model for one well.
Usage: python analysis_rev.py <audit_data_dir> <passports.csv> <out_dir>
"""
import re, sys, os, json, difflib, unicodedata
import numpy as np, pandas as pd

D, PASS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
rng = np.random.default_rng(2026)
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
HOURS = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) * 24.0     # 2024
TARIFF, DRIVE_COST = 900.0, 10e6                                            # UZS/kWh, UZS per drive (audit)
N_GRID = np.linspace(0.5, 1.0, 101)
MFR = os.environ.get('MFR_LIMITS') == '1'          # manufacturer limits for ETsV with a drive: >= 45 Hz and flow >= 80 % of nominal
if MFR: N_GRID = np.linspace(0.9, 1.0, 21)

def norm(s):                       # spacing / case / punctuation insensitive
    s = unicodedata.normalize('NFKD', str(s)).lower()
    return re.sub(r'[^a-z0-9]', '', s)

def key(s):                        # first version's matching key (kept for exact matching)
    s = norm(s)
    for a in ('kishlogi', 'qishlogi', 'mfy'):
        s = s.replace(a, '')
    return s

def skey(s):                       # settlement key for passport linkage (first token, phonetic folding)
    s = unicodedata.normalize('NFKD', str(s)).lower()
    for ch in "'ʻ‘’`":
        s = s.replace(ch, '')
    s = re.sub(r'\(.*?\)', ' ', s)
    s = re.sub(r'[^a-z ]', ' ', s)
    s = s.replace('kh', 'h').replace('x', 'h').replace('v', 'b').replace('q', 'k').replace('dj', 'j')
    t = [w for w in s.split() if w not in ('mfy', 'kishlogi', 'qishlogi', 'massivi')]
    return t[0] if t else ''

# ======================= 1. validation =======================
qc = []
raw = pd.read_csv(f'{D}/wells_monthly_2024.csv')
qc.append(('Rows in the audit table', len(raw), None))
m = raw.drop_duplicates().copy()
qc.append(('Exact duplicate rows removed', len(raw) - len(m), len(m)))
m['n'] = m.well.map(norm)
dup = m.duplicated(['n'] + MONTHS)
merged_names = m[dup].well.tolist()
m = m[~dup].copy()
qc.append(('Same well, name differs only in spacing', int(dup.sum()), len(m)))

r = pd.read_csv(f'{D}/wells_ratings.csv').dropna(subset=['pump_kva']).copy()
r['n'] = r.well.map(norm); r['k'] = r.well.map(key)
r = r.drop_duplicates(['n', 'pump_kva'])
amb_keys = set(r.groupby('k').pump_kva.nunique().loc[lambda x: x > 1].index)
m['k'] = m.well.map(key)
rk = r.drop_duplicates('k').set_index('k').pump_kva
m['pump_kva'] = m.k.map(rk)
m['match'] = np.where(m.pump_kva.notna(), 'exact', '')
# fuzzy recovery for unmatched names (unique best candidate, ratio >= 0.85, not used by another well)
used = set(m.k[m.match == 'exact'])
fuzzy = []
for i, row in m[m.match == ''].iterrows():
    sc = sorted(((difflib.SequenceMatcher(None, row.k, k).ratio(), k) for k in rk.index if k not in used), reverse=True)
    if sc and sc[0][0] >= 0.85 and (len(sc) == 1 or sc[1][0] < sc[0][0] - 0.05):
        m.loc[i, 'pump_kva'] = rk[sc[0][1]]; m.loc[i, 'match'] = 'fuzzy'; used.add(sc[0][1])
        fuzzy.append((row.well, sc[0][1], round(sc[0][0], 2)))
unmatched = m[m.match == ''].well.tolist()
m = m[m.match != ''].copy()
qc.append(('No nameplate entry (after fuzzy matching)', len(unmatched), len(m)))
amb = m.k.isin(amb_keys)
amb_names = m[amb].well.tolist()
m = m[~amb].copy()
qc.append(('Ambiguous nameplate (two ratings for one name)', int(amb.sum()), len(m)))
zero = m.total == 0
m = m[~zero].copy()
qc.append(('Zero annual consumption', int(zero.sum()), len(m)))
E = m[MONTHS].to_numpy(float)
cfm = E / (m.pump_kva.to_numpy()[:, None] * HOURS)
over = cfm.max(1) > 1.0
over_tbl = m.loc[over, ['well', 'pump_kva', 'total']].assign(max_cf=cfm.max(1)[over].round(2))
qc.append(('Monthly energy above nameplate limit', int(over.sum()), int((~over).sum())))
energy_metered_valid = float(m.total.sum())
energy_over = float(m.total[over].sum())
m = m[~over].sort_values('total', ascending=False).reset_index(drop=True)
E = m[MONTHS].to_numpy(float)
P = m.pump_kva.to_numpy(float)
cfm = E / (P[:, None] * HOURS)
m['cf'] = m.total / P / HOURS.sum()
m['cv'] = E.std(1) / E.mean(1)
m['peak_to_mean'] = E.max(1) / E.mean(1)

# ======================= 2. passport linkage =======================
pp = pd.read_csv(PASS, sep=';', dtype=str)
c = pp.columns
pas = pd.DataFrame({'name': pp[c[1]], 'hs': pd.to_numeric(pp[c[2]], errors='coerce'), 'hd': pd.to_numeric(pp[c[3]], errors='coerce'),
                    'Qt': pd.to_numeric(pp[c[4]], errors='coerce'), 'pump': pp[c[13]].fillna(''),
                    'zp': pd.to_numeric(pp[c[14]], errors='coerce')})
pas = pas[(pas.hd > pas.hs) & (pas.hd - pas.hs < 100)]                       # drop the passport with the digit error
mm = pas.pump.str.extract(r'(\d+)-(\d+)-(\d+)')
pas['Qn'] = pd.to_numeric(mm[1], errors='coerce') / 3.6
pas['Hn'] = pd.to_numeric(mm[2], errors='coerce')
pas['equipped'] = pas.Qn.notna()
pas['sk'] = pas.name.map(skey)
pas = pas.drop_duplicates(['hs', 'hd', 'Qt', 'pump'])
modal = pas[pas.equipped].pump.mode()[0]
mQn, mHn = pas.loc[pas.pump == modal, ['Qn', 'Hn']].iloc[0]
COLS = ['hs', 'hd', 'Qt', 'Qn', 'Hn', 'zp']
mZp = float(pas[pas.equipped].zp.median())
eq_pool = pas[pas.equipped][COLS].to_numpy(float)
skeys = sorted(set(pas.sk))
cands, link = [], []
for w in m.well:
    k = skey(w)
    sc = sorted(((difflib.SequenceMatcher(None, k, s).ratio(), s) for s in skeys), reverse=True)
    if k and sc[0][0] >= 0.8:
        best = [s for rt, s in sc if rt >= sc[0][0] - 1e-9]
        g = pas[pas.sk.isin(best)]
        g = g[g.equipped] if g.equipped.any() else g
        arr = g[COLS].to_numpy(float)
        arr[:, 3] = np.where(np.isnan(arr[:, 3]), mQn, arr[:, 3]); arr[:, 4] = np.where(np.isnan(arr[:, 4]), mHn, arr[:, 4])
        arr[:, 5] = np.where(np.isnan(arr[:, 5]), mZp, arr[:, 5])
        cands.append(arr); link.append(len(arr))
    else:
        cands.append(None); link.append(0)
m['n_passports'] = link

# ======================= 3. pump-system model =======================
# relative efficiency eta/eta* versus x = Q/Q_BEP from the ETsV6-16 catalogue curve (Livnynasos; BEP 17.5 m3/h, 71 %)
CURVES = {
    '6-16': (np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 17.5, 18, 20, 22]) / 17.5,
             np.array([0, 11, 23, 35, 45, 53.5, 61, 66, 70, 71, 71, 69.5, 66.5]) / 71.0),
    # ETsV6-10 catalogue curve (Livnynasos): BEP 10.5 m3/h, 72 %
    '6-10': (np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10.5, 11, 12, 13, 14, 15]) / 10.5,
             np.array([0, 11, 21.5, 32, 42, 50.5, 58, 63.5, 67.5, 70.5, 72, 72, 72, 71, 69, 66, 62]) / 72.0)}
ETA_X, ETA_Y = CURVES['6-16']
ETA_BEP_C = {'6-16': 0.71, '6-10': 0.72}           # catalogue BEP efficiencies
ETA_BEP = 0.71
def set_curve(kva):
    """5.5 kW motors belong to ETsV 6-10-110 units (manufacturer's table); other wells keep the ETsV6-16 curve."""
    global ETA_X, ETA_Y, ETA_BEP
    k_ = '6-10' if abs(kva - 5.5) < 1e-6 else '6-16'
    ETA_X, ETA_Y = CURVES[k_]; ETA_BEP = ETA_BEP_C[k_]
def eta_rel(x):
    x = np.asarray(x, float)
    y = np.interp(x, ETA_X, ETA_Y)
    y = np.where(x > ETA_X[-1], ETA_Y[-1] - 0.75 * (x - ETA_X[-1]), y)        # linear continuation beyond 22 m3/h
    return np.clip(y, 0.05, 1.0)
HW_EXP = 1.852
def solve_q(n, A, cq, a, b, f):
    """Root q >= 0 of A n^2 - cq q^2 = a + b q + f q^1.852 (left side minus right side decreases in q)."""
    n = np.asarray(n, float)
    g = lambda q: A * n**2 - cq * q**2 - (a + b * q + f * np.power(q, HW_EXP))
    lo_, hi_ = np.zeros_like(n), np.full_like(n, 5.0)
    for _ in range(36):
        mid = 0.5 * (lo_ + hi_); gm = g(mid)
        lo_ = np.where(gm > 0, mid, lo_); hi_ = np.where(gm > 0, hi_, mid)
    return np.where(g(np.zeros_like(n)) > 0, 0.5 * (lo_ + hi_), 0.0)

def curve(n, hs, hd, Qt, Qn, Hn, z, hf, cc):
    """Flow ratio q=Q/Qn, head H (m) and relative pump efficiency at speed n (vectorised).
    pump  : H = Hn[(1+c) n^2 - c q^2]
    system: H = (hs + z) + (hd - hs) Qn/Qt * q + hf q^2   (linear drawdown, quadratic friction)"""
    b = (hd - hs) * Qn / Qt
    q = solve_q(n, (1 + cc) * Hn, cc * Hn, hs + z, b, hf)
    H = (hs + z) + b * q + hf * np.power(q, HW_EXP)
    x = q / n
    eta = eta_rel(x)
    return q, H, eta

D_RISER, DIAMS, MINOR = 0.060, (0.050, 0.065, 0.080), 1.10

def hw(L, D, Q, C):
    """Hazen-Williams head loss (m) for length L (m), diameter D (m), flow Q (m3/s), coefficient C."""
    return 10.67 * L * Q**1.852 / (C**1.852 * D**4.87)

L_HOR, L_VERT = 25.04, 28.24         # field check: steel DN50, 53.28 m from the wellhead to the tank inlet
UD_FIX = 0.25                         # DN50 (measured); 0.75 would select DN65
#         # typical scheme: 25 m to the tower base, then up the Rozhnovsky tower to the tank top
P_RATIO_MAX, ETA_MOT = 1.2, 0.85

def friction(prm, C, uD):
    """Friction head at the pump flow: riser (60 mm, length = setting depth from the passport)
    plus delivery pipe to the tank inlet (25 m + 28.24 m, DN50 typical scheme or DN65 measured node), +10 % for fittings."""
    Qn, zp = prm[3] / 1000.0, prm[5]
    D = (0.050, 0.065)[min(int(uD * 2), 1)]
    return MINOR * (hw(zp, D_RISER, Qn, C) + hw(L_HOR + L_VERT, D, Qn, C))

def power_ratio(prm, z, hf, p_name):
    """Implied electrical input at the BEP duty point divided by the nameplate power."""
    H = shares(prm, z, hf)[3]
    return 9.81 * prm[3] / 1000 * H / (ETA_BEP * ETA_MOT) / p_name

def shares(prm, z, hf):
    """Static, drawdown and friction shares of the duty head (pump assumed at its BEP at fixed speed)."""
    hs, hd, Qt, Qn, Hn = prm[:5]
    dd = (hd - hs) * Qn / Qt
    Hop = hs + z + dd + hf
    return (hs + z) / Hop, dd / Hop, hf / Hop, Hop

def curve_n(n, a, b, f, cc):
    """Normalised model: pump h = n^2(1+c) - c q^2, system h = a + b q + f q^2 (a+b+f = 1)."""
    q = solve_q(n, 1 + cc, cc, a, b, f)
    h = a + b * q + f * np.power(q, HW_EXP)
    x = q / n
    return q, h, eta_rel(x)

MODE = 'bep'
def well_saving(cf_row, prm, z, hf, cc, ed, r=1.0):
    """Energy-weighted saving of one well over its months, plus effective static share."""
    hs, hd, Qt, Qn, Hn = prm[:5]
    if MODE == 'bep':
        a, b, f, Hop = shares(prm, z, hf)
        q0, spec0 = 1.0, 1.0
        q, H, et = curve_n(N_GRID, a, b, f, cc)
        se = a
    else:
        q0, H0, e0 = curve(1.0, hs, hd, Qt, Qn, Hn, z, hf, cc)
        if q0 <= 0:
            return np.nan, np.nan, np.nan
        spec0 = H0 / e0
        q, H, et = curve(N_GRID, hs, hd, Qt, Qn, Hn, z, hf, cc)
        se = (hs + z) / H0
    spec = H / (et * (1 - 0.03 * (1 - N_GRID)) * ed)
    need = np.clip(cf_row / r, 0, 1)[:, None] * q0
    if MFR: need = np.maximum(need, 0.8 * q0)
    s_m = np.where(q[None, :] >= need, spec[None, :], np.inf).min(1)
    w = cf_row * HOURS
    ok = w > 0
    sav = 1 - (w[ok] * s_m[ok] / spec0).sum() / w[ok].sum()
    return sav, se, q0

def pick(u, i, arr):
    j = int(((u + 0.6180339887 * (i + 1)) % 1.0) * len(arr))
    return arr[j]

def params_for(i, u):
    prm = (pick(u, i, cands[i]) if cands[i] is not None else pick(u, i, eq_pool)).copy()
    if OVR610 and abs(m.pump_kva[i] - 5.5) < 1e-6:
        prm[3], prm[4] = 10.0 / 3.6, 110.0
    return prm
OVR610 = False

FILTER = True
def fleet_eval(x, mask=None):
    """x = (z, C_HW, u_D, c, eta_d, u) -> fleet saving, per-well [saving, s_eff, q0, h_f, power ratio].
    Draws whose implied input power exceeds P_RATIO_MAX x nameplate are inconsistent with the metered wells and dropped."""
    z, C, cc, ed, u = x; uD = UD_FIX
    rows = []
    for i in range(len(m)):
        prm = params_for(i, u); hf = friction(prm, C, uD); set_curve(m.pump_kva[i])
        r = power_ratio(prm, z, hf, m.pump_kva[i])
        s_ = list(well_saving(cfm[i], prm, z, hf, cc, ed, r))
        if FILTER and r > P_RATIO_MAX:
            s_[0] = np.nan
        rows.append(s_ + [hf, r])
    out = np.array(rows)
    w = m.total.to_numpy(float).copy()
    ok = np.isfinite(out[:, 0]) & (mask if mask is not None else True)
    return ((out[ok, 0] * w[ok]).sum() / w[ok].sum() if ok.any() else np.nan), out

BOUNDS = np.array([[28.24, 30.24], [80, 130], [0.15, 0.35], [0.95, 0.98], [0, 1]], float)   # c: catalogue fits 0.21 (6-16) and about 0.2 (6-10)
NAMES = ['delivery head z', 'Hazen-Williams C', 'pump curve c', 'drive efficiency', 'passport choice']
K = len(NAMES)
sample = lambda n: BOUNDS[:, 0] + rng.random((n, K)) * (BOUNDS[:, 1] - BOUNDS[:, 0])

# Monte Carlo
NMC = 2000
X = sample(NMC)
res = [fleet_eval(x) for x in X]
fleet = np.array([r_[0] for r_ in res])
W = np.stack([r_[1][:, 0] for r_ in res], 1)
SE = np.stack([r_[1][:, 1] for r_ in res], 1)
Q0 = np.stack([r_[1][:, 2] for r_ in res], 1)
HF = np.stack([r_[1][:, 3] for r_ in res], 1)
PR = np.stack([r_[1][:, 4] for r_ in res], 1)
consistent_share = float((PR <= P_RATIO_MAX).mean())
FILTER = False
fleet_nofilter = np.array([fleet_eval(x)[0] for x in X[:600]])
FILTER = True
m['sav_p05'], m['sav_p50'], m['sav_p95'] = np.nanpercentile(W, [5, 50, 95], axis=1)
m['s_p05'], m['s_p50'], m['s_p95'] = np.nanpercentile(SE, [5, 50, 95], axis=1)
m['q0_p50'] = np.nanpercentile(Q0, 50, axis=1)
infeasible_share = float(np.isnan(W).mean())
linked_mask = (m.n_passports > 0).to_numpy()
fleet_linked = np.array([fleet_eval(x, linked_mask)[0] for x in X[:600]])
fleet_unlinked = np.array([fleet_eval(x, ~linked_mask)[0] for x in X[:600]])

# Sobol (Saltelli 2010 / Jansen estimators), convergence N = 256 vs 512, bootstrap CI at N = 512
def sobol(NS):
    A, B = sample(NS), sample(NS)
    fA = np.array([fleet_eval(x)[0] for x in A]); fB = np.array([fleet_eval(x)[0] for x in B])
    fAB = []
    for k in range(K):
        ABk = A.copy(); ABk[:, k] = B[:, k]
        fAB.append(np.array([fleet_eval(x)[0] for x in ABk]))
    return fA, fB, fAB
def indices(fA, fB, fAB, idx=None):
    idx = np.arange(len(fA)) if idx is None else idx
    a, b = fA[idx], fB[idx]; V = np.var(np.r_[a, b], ddof=1)
    return ([float(np.mean(b * (f[idx] - a)) / V) for f in fAB], [float(0.5 * np.mean((a - f[idx]) ** 2) / V) for f in fAB])
NSOB = int(os.environ.get('NSOB', '1024'))
fA, fB, fAB = sobol(NSOB)
s1, st = indices(fA, fB, fAB)
sobol_nan = int(np.isnan(np.r_[fA, fB, np.concatenate(fAB)]).sum())
S1, ST = dict(zip(NAMES, s1)), dict(zip(NAMES, st))
boot = [indices(fA, fB, fAB, rng.integers(0, NSOB, NSOB)) for _ in range(300)]
ST_CI = {n: [float(np.percentile([b[1][k] for b in boot], q)) for q in (2.5, 97.5)] for k, n in enumerate(NAMES)}
S1_CI = {n: [float(np.percentile([b[0][k] for b in boot], q)) for q in (2.5, 97.5)] for k, n in enumerate(NAMES)}
gA, gB, gAB = sobol(NSOB // 2)
_h = indices(gA, gB, gAB)
ST_256 = dict(zip(NAMES, _h[1])); S1_half = dict(zip(NAMES, _h[0]))
# delivery-head sensitivity: wells feeding the network instead of a tower (delivery head 15-25 m)
X_net = X[:400].copy(); X_net[:, 0] = 15 + rng.random(400) * 10
fleet_net = np.array([fleet_eval(x)[0] for x in X_net])

# scenario: pump models recorded in the passports taken at face value (dimensional operating point)
MODE = 'passport_pump'
FILTER = False
NSC = 400
Xs = sample(NSC)
rs = [fleet_eval(x) for x in Xs]
fleet_pp = np.array([r_[0] for r_ in rs])
Q0pp = np.stack([r_[1][:, 2] for r_ in rs], 1)
# implied electrical input at the fixed-speed operating point (BEP efficiency 0.65, motor 0.85)
pin = []
for j, x in enumerate(Xs[:100]):
    z, C, cc, ed, u = x; uD = UD_FIX
    for i in range(len(m)):
        prm = params_for(i, u); hs, hd, Qt, Qn, Hn = prm[:5]; hf = friction(prm, C, uD); set_curve(m.pump_kva[i])
        q0, H0, e0 = curve(1.0, hs, hd, Qt, Qn, Hn, z, hf, cc)
        if q0 > 0:
            pin.append(9.81 * q0 * Qn / 1000 * H0 / (ETA_BEP * e0 * ETA_MOT) / m.pump_kva[i])
pin = np.array(pin)
scenario_pp = dict(fleet_p05_p50_p95=[float(v) for v in np.nanpercentile(fleet_pp, [5, 50, 95])],
                   q0_median=float(np.nanmedian(Q0pp)), power_ratio_median=float(np.median(pin)),
                   power_ratio_share_gt_1=float((pin > 1).mean()))
MODE = 'bep'
FILTER = True
OVR610 = True
_r = [fleet_eval(x) for x in Xs]
scenario_610 = dict(fleet_p05_p50_p95=[float(v) for v in np.nanpercentile([r_[0] for r_ in _r], [5, 50, 95])],
    power_ratio_median=float(np.median(np.stack([r_[1][:, 4] for r_ in _r]))))
OVR610 = False

# economics: scenario table
codes = [f'W{i:02d}' for i in range(1, len(m) + 1)]
m['code'] = codes
for p_, col in ((50, 'sav_p50'), (95, 'sav_p95')):
    m[f'kwh{p_}'] = m[col].clip(lower=0) * m.total
    m[f'pb{p_}'] = np.where(m[f'kwh{p_}'] > 0, DRIVE_COST / (m[f'kwh{p_}'] * TARIFF), np.inf)
def scen(sel, col):
    kwh = (m.loc[sel, col].clip(lower=0) * m.loc[sel, 'total']).sum()
    return dict(n=int(sel.sum()), kwh=float(kwh), payback=float(sel.sum() * DRIVE_COST / (kwh * TARIFF)) if kwh > 0 else float('inf'))
allw = np.ones(len(m), bool)
cand95 = (m.pb95 < 5).to_numpy()
cand50 = (m.pb50 < 5).to_numpy()
E_tot = float(m.total.sum())
econ_fleet = {f'p{q}': dict(saving=float(np.nanpercentile(fleet, q)), kwh=float(np.nanpercentile(fleet, q) * E_tot),
                            payback=float(len(m) * DRIVE_COST / max(np.nanpercentile(fleet, q) * E_tot * TARIFF, 1e-9)))
              for q in (5, 50, 95)}
econ = {'fleet': econ_fleet, 'all_p50': scen(allw, 'sav_p50'), 'all_p95': scen(allw, 'sav_p95'),
        'cand95_p50': scen(cand95, 'sav_p50'), 'cand95_p95': scen(cand95, 'sav_p95'),
        'n_pb5_at_p50': int(cand50.sum()), 'n_pb5_at_p95': int(cand95.sum())}

# ======================= 4. efficiency-parabola check =======================
# K80-65-160 datasheet at one site (dissertation Table 3.1.8): eta_nom 0.70; catalogue eta at 48 % flow 0.51
parab_check = dict(x=0.48, eta_cat=0.51, eta_parab=float(0.70 * (2 * 0.48 - 0.48**2)))

# ======================= 5. daily PLC simulation =======================
z_c, c_c, ed_c = 29.24, 0.6, 0.965                   # central parameter values
C_c, uD_c = 105.0, UD_FIX                             # Hazen-Williams C, DN65 (measured node)
GAIN, LSET, QMIN = 0.08, 3.0, 0.5
if len(sys.argv) > 4:
    GAIN, LSET, QMIN = map(float, sys.argv[4:7])
SIM = {}
PROFILES = {'design': [.55, .45, .40, .40, .45, .70, 1.25, 1.60, 1.50, 1.20, 1.05, 1.00, 1.00, .95, .90, .95, 1.05, 1.30, 1.55, 1.73, 1.45, 1.10, .85, .65],
            'flat': [1.0] * 24,
            'two peaks': [.3, .3, .3, .3, .4, 1.0, 2.2, 2.2, 1.4, .8, .7, .7, .7, .7, .7, .8, 1.0, 1.6, 2.2, 2.2, 1.4, .8, .5, .4]}
def simulate(strategy, prm_, days=7, dt=60.0, area=7.07, lo=1.0, hi=4.0, band=1.0, gain=GAIN, L_SET=LSET, qmin=QMIN, profile='design', vol=1.0):
    """Tank of 30 m3 (3.0 m diameter); fixed speed: level switch lo/hi;
    VFD rule: speed from the look-up table (minimum specific energy that still meets the daily volume),
    stop at hi, restart at hi-band, full speed below lo."""
    a, b, f, Hop = shares(prm_, z_c, friction(prm_, C_c, uD_c))
    Qn = prm_[3]
    Qfix = Qn / 1000 * 3600                                                # m3/h at fixed speed (BEP)
    act = cfm[0][cfm[0] > 0]
    Vday = vol * float(np.mean(act)) * Qfix * 24                           # mean daily volume of the months in service
    prof = np.array(PROFILES[profile], float)
    prof = prof / prof.mean()
    t = np.arange(0, days * 24, dt / 3600)
    lvl, on = 2.5, False
    L0 = lvl
    L, S, N, Pw = [], 0, [], 0.0
    Vin = Vdem = Vunmet = 0.0
    q, H, et = curve_n(N_GRID, a, b, f, c_c)
    spec = H / (et * (1 - 0.03 * (1 - N_GRID)) * ed_c)
    target = Vday / 24.0                                                   # m3/h mean
    feas = (q * Qfix >= 1.2 * target) & ((q >= 0.8 * q[-1]) if MFR else True)                                       # 20 % reserve for the peak hours
    n_best = N_GRID[np.argmin(np.where(feas, spec, np.inf))]
    n_min = N_GRID[np.argmax(q * Qfix >= qmin * target)]                 # lowest useful speed
    for th in t:
        dem = target * prof[int(th) % 24]
        if strategy == 'fixed':
            if lvl <= lo: on = True
            if lvl >= hi: on = False
            n_now = 1.0 if on else 0.0
        else:                                                              # level-tracking speed around the LUT value
            if lvl >= hi: on = False
            elif lvl <= hi - band: on = True
            n_now = float(np.clip(n_best + gain * (L_SET - lvl), n_min, 1.0)) if on else 0.0
            if lvl <= lo:
                n_now = 1.0
        if n_now > 0:
            qq, hh, ee = curve_n(n_now, a, b, f, c_c)
            Qin = float(qq) * Qfix
            pw = 9.81 * (Qin / 3600) * float(hh) * Hop / (ETA_BEP * ETA_MOT * float(ee) * (1 - 0.03 * (1 - n_now)) * (ed_c if strategy != 'fixed' else 1.0))
        else:
            Qin, pw = 0.0, 0.0
        if n_now > 0 and (not N or N[-1] == 0):
            S += 1
        new = lvl + (Qin - dem) * dt / 3600 / area
        if new < 0:
            Vunmet += -new * area; new = 0.0
        lvl = min(new, 4.24)
        Vin += Qin * dt / 3600; Vdem += dem * dt / 3600
        Pw += pw * dt / 3600
        L.append(lvl); N.append(n_now)
    vol = Vin
    dS = (lvl - L0) * area
    return dict(t=t, L=np.array(L), N=np.array(N), kwh_per_m3=Pw / vol, starts_per_day=S / days, min_level=float(np.min(L)),
                n_best=float(n_best), Vday=Vday, V_in=float(Vin), V_demand=float(Vdem), V_unmet=float(Vunmet),
                storage_start=float(L0 * area), storage_end=float(lvl * area),
                balance_error=float(Vin - (Vdem - Vunmet) - dS), runtime_h_per_day=float(np.mean(np.array(N) > 0) * 24), kwh_total=float(Pw))
def corr_saving(r0, r):
    """Saving at equal final storage: the storage difference to the level switch is charged at the setting's own specific energy."""
    e_r = r['kwh_total'] + (r0['storage_end'] - r['storage_end']) * r['kwh_per_m3']
    return 1 - e_r / r0['kwh_total']
i_hi = int(m.sav_p50.idxmax())                                     # well with the highest median saving
sim_sum = {}
for tag, i_w in (('W01', 0), (m.code[i_hi] if 'code' in m else f'W{i_hi+1:02d}', i_hi)):
    prm_w = params_for(i_w, 0.5); set_curve(m.pump_kva[i_w])
    cf_keep = cfm[0].copy(); cfm[0] = cfm[i_w]                     # simulate() uses the duty of row 0
    SIM[f'{tag}_fixed'] = simulate('fixed', prm_w)
    SIM[f'{tag}_vfdE'] = simulate('vfd', prm_w, gain=0.08, L_SET=3.0)     # energy priority
    SIM[f'{tag}_vfdS'] = simulate('vfd', prm_w, gain=0.15, L_SET=3.0)     # start priority
    cfm[0] = cf_keep
    a_, b_, f_, H_ = shares(prm_w, z_c, friction(prm_w, C_c, uD_c))
    sim_sum[tag] = {st: {kk: SIM[f'{tag}_{st}'][kk] for kk in ('kwh_per_m3', 'kwh_total', 'starts_per_day', 'min_level', 'n_best', 'Vday', 'V_in',
                                                           'V_demand', 'V_unmet', 'storage_start', 'storage_end', 'balance_error',
                                                           'runtime_h_per_day')} for st in ('fixed', 'vfdE', 'vfdS')}
    for st in ('vfdE', 'vfdS'):
        sim_sum[tag][f'saving_raw_{st}'] = 1 - SIM[f'{tag}_{st}']['kwh_per_m3'] / SIM[f'{tag}_fixed']['kwh_per_m3']
        sim_sum[tag][f'saving_{st}'] = corr_saving(SIM[f'{tag}_fixed'], SIM[f'{tag}_{st}'])
    sim_sum[tag]['s'] = float(a_)
sim_sum['high_well'] = f'W{i_hi+1:02d}'
# controller under varying demand (best-ranked well)
variants = {}
cf_keep = cfm[0].copy(); cfm[0] = cfm[i_hi]; prm_w = params_for(i_hi, 0.5); set_curve(m.pump_kva[i_hi])
for prof_ in PROFILES:
    for vol_ in (0.75, 1.0, 1.25):
        r0 = simulate('fixed', prm_w, profile=prof_, vol=vol_)
        rE = simulate('vfd', prm_w, gain=0.08, L_SET=3.0, profile=prof_, vol=vol_)
        rS = simulate('vfd', prm_w, gain=0.15, L_SET=3.0, profile=prof_, vol=vol_)
        variants[f'{prof_}|{vol_}'] = dict(saving_E=corr_saving(r0, rE), saving_S=corr_saving(r0, rS),
                                           starts_fixed=r0['starts_per_day'], starts_E=rE['starts_per_day'], starts_S=rS['starts_per_day'],
                                           unmet=max(r0['V_unmet'], rE['V_unmet'], rS['V_unmet']), min_level=min(r0['min_level'], rE['min_level'], rS['min_level']))
cfm[0] = cf_keep
sim_sum['variants'] = variants

# ======================= outputs =======================
import os
os.makedirs(f'{OUT}/data', exist_ok=True)
m[['code', 'well']].to_csv(f'{OUT}/data/well_codes_PRIVATE.csv', index=False)
pub = m[['code', 'pump_kva'] + MONTHS + ['total']].rename(columns={'pump_kva': 'nameplate_kW', 'total': 'annual_kWh'})
pub.to_csv(f'{OUT}/data/wells_monthly_2024_anonymised.csv', index=False)
# anonymised model inputs (passport-derived hydraulics, no names): candidate boreholes per well and the equipped pool
rows_in = []
for i in range(len(m)):
    arr = cands[i] if cands[i] is not None else None
    if arr is None:
        rows_in.append(dict(code=m.code[i], linked=0, candidate=0, hs='', hd='', Q_test='', Qn='', Hn='', setting_depth=''))
    else:
        for j, r_ in enumerate(arr):
            rows_in.append(dict(code=m.code[i], linked=1, candidate=j + 1, hs=r_[0], hd=r_[1], Q_test=r_[2], Qn=round(r_[3], 3), Hn=r_[4], setting_depth=r_[5]))
pd.DataFrame(rows_in).to_csv(f'{OUT}/data/model_inputs_linked_wells.csv', index=False)
pd.DataFrame(eq_pool, columns=['hs', 'hd', 'Q_test', 'Qn', 'Hn', 'setting_depth']).round(3).to_csv(f'{OUT}/data/passport_pool_equipped.csv', index=False)
m.drop(columns=['n', 'k']).to_csv(f'{OUT}/data/well_metrics_PRIVATE.csv', index=False)
np.save(f'{OUT}/data/fleet.npy', fleet)
np.savez(f'{OUT}/data/sim.npz', **{f'{k}_{kk}': SIM[k][kk] for k in SIM for kk in ('t', 'L', 'N')})
summary = dict(
    qc=[dict(step=a, removed=b, remaining=c_) for a, b, c_ in qc],
    merged_names=merged_names, fuzzy=fuzzy, unmatched=unmatched, ambiguous=amb_names,
    over=over_tbl.to_dict('records'), energy_valid_kwh=energy_metered_valid, energy_over_kwh=energy_over,
    n_wells=len(m), energy_kwh=float(m.total.sum()),
    cf_median=float(m.cf.median()), cf_q1=float(m.cf.quantile(.25)), cf_q3=float(m.cf.quantile(.75)), cf_max=float(m.cf.max()),
    zero_month_share=float((E == 0).mean()), peak_to_mean_median=float(m.peak_to_mean.median()),
    linked=int((m.n_passports > 0).sum()), passports_per_link_median=float(m.n_passports[m.n_passports > 0].median()),
    modal_pump=modal, s_eff_median=float(np.nanmedian(SE)), s_eff_q=[float(x) for x in np.nanpercentile(SE, [5, 25, 75, 95])],
    q0_median=float(np.nanmedian(Q0)), q0_share_gt_1_2=float(np.nanmean(Q0 > 1.2)), infeasible_share=infeasible_share,
    fleet_p05_p50_p95=[float(x) for x in np.nanpercentile(fleet, [5, 50, 95])], prob_negative=float((fleet < 0).mean()),
    S1=S1, ST=ST, S1_CI=S1_CI, ST_CI=ST_CI, ST_256=ST_256, S1_half=S1_half, NSOB=NSOB, sobol_nan=sobol_nan,
    fleet_net=[float(x) for x in np.nanpercentile(fleet_net, [5, 50, 95])], bounds=BOUNDS.tolist(),
    n_55=int((m.pump_kva == 5.5).sum()), psi_clipped=float(np.mean([np.mean(cfm[i] / 1.0 > 1) for i in range(len(m))])),
    fleet_linked=[float(x) for x in np.nanpercentile(fleet_linked, [5, 50, 95])],
    fleet_unlinked=[float(x) for x in np.nanpercentile(fleet_unlinked, [5, 50, 95])],
    hf_q=[float(x) for x in np.nanpercentile(HF, [5, 50, 95])], consistent_share=consistent_share,
    power_ratio_q=[float(x) for x in np.percentile(PR, [5, 50, 95])],
    scenario_610=scenario_610, fleet_nofilter=[float(x) for x in np.nanpercentile(fleet_nofilter, [5, 50, 95])], econ=econ, scenario_passport_pump=scenario_pp, parab_check=parab_check, sim=sim_sum,
)
json.dump(summary, open(f'{OUT}/data/summary.json', 'w', encoding='utf-8'), indent=1, default=str, ensure_ascii=False)
print(json.dumps(summary, indent=1, default=str, ensure_ascii=False))
print(m[['code', 'well', 'pump_kva', 'total', 'cf', 'n_passports', 's_p50', 'q0_p50', 'sav_p05', 'sav_p50', 'sav_p95', 'pb50', 'pb95']].head(15).round(3).to_string())
