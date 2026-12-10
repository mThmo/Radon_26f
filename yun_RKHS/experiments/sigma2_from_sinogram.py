import os, sys, numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2

def diffs(a, order):
    return np.diff(a, n=order, axis=0)

W = {2: np.array([1, 4, 1]), 3: np.array([1, 9, 9, 1])}       # squared binomial weights
C = {2: 6.0, 3: 20.0}

def poisson_part(Nt, order):
    inv = 1.0 / np.maximum(Nt, 1.0)                              # 1/lambda estimated from pseudo-counts
    w = W[order]; L = inv.shape[0] - order
    return sum(w[k] * inv[k:k + L] for k in range(order + 1))

def estimators(y, I0, order):
    d2 = diffs(y, order) ** 2; P = poisson_part(I0 * np.exp(-y), order)
    mean_est = (d2.mean() - P.mean()) / C[order]
    med = chi2.median(1)
    f = lambda s2: np.median(d2 / (P + C[order] * s2)) - med   # robust: standardized residuals ~ chi2_1
    lo, hi = 0.0, 10.0
    robust = 0.0 if f(lo) <= 0 else brentq(f, lo, hi)
    return mean_est, robust

rows = []
for run in sys.argv[1:]:
    res = pd.read_csv(os.path.join(run, "results.csv")).drop_duplicates(["image", "level", "seed"])
    for _, r in res.iterrows():
        d = os.path.join(run, "recon", f"{r.image}_{r.level}_seed{r.seed}")
        if not os.path.isfile(os.path.join(d, "sino_y.npy")): continue
        y, p = np.load(os.path.join(d, "sino_y.npy")), np.load(os.path.join(d, "sino_p.npy"))
        out = dict(run=os.path.basename(run), image=r.image, level=r.level, s2_true=r.sigma ** 2)
        for o in (2, 3):
            out[f"mean{o}"], out[f"robust{o}"] = estimators(y, r.I0, o)
            out[f"bias{o}"] = (diffs(p, o) ** 2).mean() / C[o]          # signal-curvature part (uses truth; diagnostic only)
        rows.append(out)
df = pd.DataFrame(rows)
pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.5f}")
print(df.to_string(index=False))
m = df[df.s2_true > 0]
for c in ("mean2", "robust2", "mean3", "robust3"):
    rel = m[c] / m.s2_true
    print(f"{c:8s} ratio est/true on s=0.3 samples: median {rel.median():.2f}, range {rel.min():.2f}-{rel.max():.2f}")
z = df[df.s2_true == 0]
for c in ("robust2", "robust3"):
    print(f"{c:8s} on s=0 samples (true 0): median {z[c].median():.5f}, max {z[c].max():.5f}")
