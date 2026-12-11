"""Study 046 step 1 (base model only): feature vectors, shared-code fits (energies and widths) for one (seed, mix).
Usage: python feat046.py SEED MIX"""
import sys
from common046 import *
torch.set_num_threads(int(os.environ.get('NT', '2')))

def main(seed, mix):
    t0 = time.time(); base, S = prepare(seed, mix)
    Fh, F, G6, pi0f = route_features(base, S, seed, mix)
    G045 = np.array(json.load(open(os.path.join(DATA045, 'pred', f'gram6_{mix}_seed{seed}.json')))['G6'])
    chk = float(np.abs(G6 - G045).max() / np.abs(G045).max())
    pi0 = np.array(json.load(open(os.path.join(DATA045, 'pred', f'pred_{mix}_seed{seed}.json')))['pi0'])
    out = dict(seed=seed, mix=mix, pi0=pi0.tolist(), G6=G6.tolist(), check_vs_045=chk)
    lp0 = np.log(pi0)
    probes = []
    for obj in ('sft', 'ul', 'dpo', 'rl'):
        probes.append(ro.dJ_dy(np.zeros(6), obj, lp0, lam=1.0))
    for name, codes in (('full', ro.CODES_FULL), ('min', ro.CODES_MIN)):
        fe = ro.fit_code_energies(G6, pi0, codes)
        fw = ro.fit_code_widths(F, pi0, codes, fe['alpha_W'], fe['alpha_C'], n_probe=400, seed=seed, extra_probes=probes)
        out[name] = dict(energy=fe, width=fw)
    np.savez(os.path.join(WORK, f'f046_{mix}_seed{seed}.npz'), F=F.numpy(), Fh=Fh.numpy())
    json.dump(out, open(os.path.join(DATA046, 'pred', f'feat_{mix}_seed{seed}.json'), 'w'))
    print(f"{mix} {seed}: check vs 045 {chk:.1e}; code fit rel err (route block) full {out['full']['energy']['rel_err']:.3f} "
          f"min {out['min']['energy']['rel_err']:.3f}; 6x6 full {out['full']['energy']['rel_err6']:.3f}; width fit corr full "
          f"{out['full']['width']['corr']:.3f} min {out['min']['width']['corr']:.3f}  {time.time() - t0:.0f}s", flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
