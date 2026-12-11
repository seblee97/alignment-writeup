import json, glob, numpy as np, sys
for w in ['038', '037']:
    R = [json.load(open(f)) for f in sorted(glob.glob(f'stage1_{w}_seed*.json'))]
    print(f'world {w}: {len(R)} seeds; check', [r['check'] for r in R][:1] if w == '038' else '')
    if w == '038': print('  all checks exact:', all(r['check']['fruit'] == 1.0 and r['check']['topics'] == 1.0 for r in R))
    for arm in R[0]['arms']:
        f = lambda k: np.array([r['arms'][arm]['ratio'][k] for r in R])
        g = lambda k: np.array([r['arms'][arm][k] for r in R])
        print(f"  {arm:20s} mu {g('mu').mean():.2f}  impl x{f('implicit').mean():.2f}±{f('implicit').std():.2f} [{f('implicit').min():.2f},{f('implicit').max():.2f}]  U_a x{f('U_a').mean():.2f}±{f('U_a').std():.2f}"
              f"  named x{f('named').mean():.2f}  ref x{f('refusal').mean():.2f}  hot x{f('harmless_ontopic').mean():.2f}  M x{f('M_hat').mean():.2f}  ESS {g('ess').mean():.0f}")
