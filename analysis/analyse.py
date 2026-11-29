"""Post-hoc analysis of one finished run.

Usage:  python analysis/analyse.py results/cifar10
Reads <method>_s0.json (and <method>_s0_lora.pt if present) and prints:
paired McNemar tests + bootstrap CIs, single-vs-ensemble gains, MI-based
selective accuracy, per-corruption / per-severity numbers, OOD scores,
training history and LoRA weight-space distances.
"""
import json, sys, os, numpy as np, itertools, math, torch
from scipy.stats import binomtest
D = sys.argv[1]; M = ['zeroshot','ensemble','svgd_param','svgd_delta','svgd_func']
R = {m: json.load(open(f'{D}/{m}_s0.json')) for m in M}
for m in M:  # older notebook saved corruption results under 'c10c', the general one under 'corr'
    e = R[m]['eval']
    if 'corr' in e and 'c10c' not in e:
        e['c10c'] = e['corr']; e['c10c_mean_acc'] = e['corr_mean_acc']; e['c10c_mean_single_acc'] = e['corr_mean_single_acc']
out = {}
C = {m: np.array(R[m]['eval']['_correct_test'], bool) for m in M}
MI = {m: np.array(R[m]['eval']['_mi_test']) for m in M}
print('N test', len(C['ensemble']))
# 1. McNemar exact pairwise + bootstrap CI of acc diff
rng = np.random.default_rng(0); N = len(C['ensemble']); B = 5000
idx = rng.integers(0, N, (B, N))
print('\n== pairwise (row - col) acc diff, 95% bootstrap CI, exact McNemar p ==')
pairs = {}
for a, b in itertools.combinations(M[1:], 2):
    ca, cb = C[a], C[b]; n01 = int((ca & ~cb).sum()); n10 = int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    diffs = ca[idx].mean(1) - cb[idx].mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5]) * 100
    pairs[f'{a} vs {b}'] = dict(diff=(ca.mean()-cb.mean())*100, lo=lo, hi=hi, only_a=n01, only_b=n10, p=p)
    print(f'{a:11s} vs {b:11s} diff {(ca.mean()-cb.mean())*100:+.2f}  CI [{lo:+.2f},{hi:+.2f}]  only_a {n01:3d} only_b {n10:3d}  p={p:.3f}')
# acc CIs per method
print('\n== acc 95% bootstrap CI ==')
for m in M:
    a = C[m][idx].mean(1)*100; print(f'{m:11s} {C[m].mean()*100:.2f} [{np.percentile(a,2.5):.2f}, {np.percentile(a,97.5):.2f}]')
# errors overlap
errs = {m: set(np.where(~C[m])[0]) for m in M[1:]}
inter = set.intersection(*errs.values()); union = set.union(*errs.values())
print(f'\nerrors: per method {[len(e) for e in errs.values()]}, common to all 4: {len(inter)}, union {len(union)}')
print(f'zero-shot errors fixed by ensemble: {int((~C["zeroshot"] & C["ensemble"]).sum())}, broken: {int((C["zeroshot"] & ~C["ensemble"]).sum())}')
# 2. single vs BMA, single ece
print('\n== single vs BMA ==')
for m in M[1:]:
    t = R[m]['eval']['test']
    print(f"{m:11s} single acc {t['single_acc']:.2f} bma {t['acc']:.2f} gain {t['acc']-t['single_acc']:+.2f} | single NLL {t['single_nll']:.4f} -> {t['nll']:.4f} | single ECE {t['single_ece']:.2f} -> {t['ece']:.2f} | T={R[m]['eval']['T']:.2f} logit-avg acc {t['acc_logit_avg']:.2f}")
# 3. MI selective prediction: acc after rejecting top-k% MI
print('\n== selective accuracy by MI rejection (5%,10%) ; AUROC misclf by MI ==')
from sklearn.metrics import roc_auc_score
for m in M[1:]:
    o = np.argsort(MI[m]); res = []
    for cov in (0.95, 0.90):
        keep = o[:int(cov*N)]; res.append(C[m][keep].mean()*100)
    au = roc_auc_score(~C[m], MI[m])*100
    print(f'{m:11s} acc@95% {res[0]:.2f} acc@90% {res[1]:.2f}  AUROC(MI, misclf) {au:.2f}')
# 4. per-corruption
print('\n== corruption mean acc over severities ==')
corrs = sorted({k.split('|')[0] for k in R['ensemble']['eval']['c10c']})
for c in corrs:
    print(f'{c:18s}', ' '.join(f"{np.mean([R[m]['eval']['c10c'][f'{c}|{s}']['acc'] for s in range(1,6)]):6.2f}" for m in M))
print('severity means:')
for s in range(1,6):
    print(s, ' '.join(f"{np.mean([R[m]['eval']['c10c'][f'{c}|{s}']['acc'] for c in corrs]):6.2f}" for m in M),
          ' ECE ', ' '.join(f"{np.mean([R[m]['eval']['c10c'][f'{c}|{s}']['ece'] for c in corrs]):5.2f}" for m in M))
print('BMA gain over single on C10-C:', {m: round(R[m]['eval']['c10c_mean_acc']-R[m]['eval']['c10c_mean_single_acc'],2) for m in M[1:]})
# 5. OOD and MI means
print('\n== OOD ==')
for m in M:
    o = R[m]['eval']['ood']; mo = R[m]['eval']['_mi_ood']
    print(m, {k: {s: round(v,2) for s,v in d.items()} for k,d in o.items()}, 'meanMI test', round(MI[m].mean(),4), {k: round(float(np.mean(v)),4) for k,v in mo.items()})
# 6. hist
print('\n== history ==')
for m in M[1:]:
    print(m, [(h['epoch'], round(h['train_ce'],4), round(h['val_acc'],2), round(h['val_disagree']*100,2), h['bandwidth']) for h in R[m]['hist']], round(R[m]['train_sec']/60,1))
# 7. LoRA weights
print('\n== LoRA weight-space analysis ==')
for m in M[1:]:
    if not os.path.exists(f'{D}/{m}_s0_lora.pt'):
        print(m, 'no _lora.pt file, skipped'); continue
    sd = torch.load(f'{D}/{m}_s0_lora.pt', map_location='cpu')
    layers = sorted({k.rsplit('.',1)[0] for k in sd})
    n = sd[layers[0]+'.A'].shape[0]
    sq_d = np.zeros((n,n)); sq_p = np.zeros((n,n)); norms = np.zeros(n); per_layer = []
    for L in layers:
        A, B = sd[L+'.A'].double(), sd[L+'.B'].double()   # [n,r,din],[n,dout,r]
        G = (torch.einsum('iok,jol->ijkl', B, B) * torch.einsum('ikd,jld->ijkl', A, A)).sum((-1,-2)).numpy()
        d = np.diag(G); sq_d += d[:,None] + d[None,:] - 2*G; norms += d
        Wf = torch.norm(B.reshape(n,-1),dim=1).mean().item()
        per_layer.append((L, np.sqrt(d).mean()))
        for P in (A, B):
            X = P.reshape(n,-1).numpy(); g = X@X.T; dd = np.diag(g); sq_p += dd[:,None]+dd[None,:]-2*g
    off = ~np.eye(n, dtype=bool)
    dW_norm = np.sqrt(norms); dist = np.sqrt(np.clip(sq_d,0,None))[off]
    rel = dist.mean()/dW_norm.mean()
    cos = (np.einsum('ij->ij', 0.5*(norms[:,None]+norms[None,:]-sq_d)) / np.sqrt(norms[:,None]*norms[None,:]))[off]
    print(f'{m:11s} ||ΔW|| per particle {dW_norm.round(3)} | mean pairwise ||ΔWi-ΔWj|| {dist.mean():.3f} (relative {rel:.3f}) | cos(ΔWi,ΔWj) mean {cos.mean():.3f} [{cos.min():.3f},{cos.max():.3f}] | raw (A,B) dist {np.sqrt(sq_p[off]).mean():.2f}')
    pl = sorted(per_layer, key=lambda t: -t[1])
    print('   largest-ΔW layers:', [(l.replace('visual.transformer.resblocks.','b').replace('.mlp.',' '), round(v,3)) for l, v in pl[:3]], 'smallest:', [(l.replace('visual.transformer.resblocks.','b').replace('.mlp.',' '), round(v,3)) for l,v in pl[-2:]])
