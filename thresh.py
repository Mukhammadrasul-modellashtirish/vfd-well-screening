"""Sensitivity of the fleet result to the nameplate threshold (1.0 vs 1.2)."""
import sys, json
src = open(sys.argv[1], encoding='utf-8').read()
src = src.replace('over = cfm.max(1) > 1.0', 'over = cfm.max(1) > THR')
head = src.split('# Monte Carlo')[0]
sys.argv = [sys.argv[1], sys.argv[2], sys.argv[3], 'x']
out = {}
for thr in (1.0, 1.2):
    g = {'THR': thr}
    exec(head, g)
    np = g['np']
    rng = np.random.default_rng(7)
    B = g['BOUNDS']
    X = B[:, 0] + rng.random((600, len(B))) * (B[:, 1] - B[:, 0])
    f = np.array([g['fleet_eval'](x)[0] for x in X])
    out[thr] = dict(n=len(g['m']), kwh=float(g['m'].total.sum()), p=[float(v) for v in np.percentile(f, [5, 50, 95])])
print(json.dumps(out, indent=1))
