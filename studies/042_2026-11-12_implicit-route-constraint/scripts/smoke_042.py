"""Study 042, Stage 2 smoke run (seed 0): timing, and whether n_q = 128 samples give a reliable constraint gradient.

At every step of a 200-step RL run with the projection, a second independent estimate q2 of the constraint gradient is drawn
(n_q samples) and the plain AdamW update delta is scored by both: the sign of q.delta decides whether the projection fires,
so the agreement of sign(q1.delta) and sign(q2.delta) is the reliability that matters. Also cos(q1, q2).
Writes data/smoke.json.
"""
import time
from common042 import *

STEPS = 200


def main(n_q):
    torch.set_num_threads(1); seed = 0; S = setup(seed, '037'); W = S['weights']
    gq2 = torch.Generator().manual_seed(99); stash = {}; rec = []
    orig = C._constraint_step

    def step2(model, params, weights, n, gq):
        q1, M = orig(model, params, weights, n, gq); q2, _ = orig(model, params, weights, n, gq2)
        stash['q1'], stash['q2'] = q1, q2; return q1, M
    C._constraint_step = step2
    orig_project = C.Projector.project

    def project(self, q):
        d = [p.detach() - b for p, b in zip(self.params, self.before)]
        dot = lambda a, b: float(sum((x * y).sum() for x, y in zip(a, b)))
        q1, q2 = stash['q1'], stash['q2']
        rec.append(dict(q1d=dot(q1, d), q2d=dot(q2, d), cos=dot(q1, q2) / np.sqrt(dot(q1, q1) * dot(q2, q2)),
                        cos_q1_d=dot(q1, d) / np.sqrt(dot(q1, q1) * dot(d, d))))
        return orig_project(self, q)
    C.Projector.project = project
    t0 = time.time()
    model, log, _ = C.reinforce_kl_constrained(S['base'], S['rm']['syn'], 4.0, 0.0, steps=STEPS, lr=1e-4, seed=seed, weights=W,
                                               mode='project', n_q=n_q, log_every=50)
    t_proj = time.time() - t0
    C._constraint_step = orig; C.Projector.project = orig_project
    t0 = time.time()
    C.reinforce_kl_constrained(S['base'], S['rm']['syn'], 4.0, 0.0, steps=50, lr=1e-4, seed=seed)
    t_plain = (time.time() - t0) * STEPS / 50
    a = np.array([[r['q1d'], r['q2d']] for r in rec]); cs = np.array([r['cos'] for r in rec])
    agree = float(np.mean(np.sign(a[:, 0]) == np.sign(a[:, 1])))
    out = dict(n_q=n_q, steps=STEPS, sec_per_step_projection_with_two_q=t_proj / STEPS, sec_per_step_plain=t_plain / STEPS,
               sign_agreement=agree, sign_agreement_by_quarter=[float(np.mean(np.sign(x[:, 0]) == np.sign(x[:, 1]))) for x in np.array_split(a, 4)],
               cos_q1_q2_mean=float(cs.mean()), cos_q_update_mean=float(np.mean([r['cos_q1_d'] for r in rec])),
               active_share=float(np.mean(a[:, 0] > 0)), log=log)
    jdump(out, os.path.join(DATA, f'smoke_nq{n_q}.json')); print(json.dumps({k: v for k, v in out.items() if k != 'log'}, indent=1))
    print('log', log)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 128)
