"""Images for the talk (bd blkMgc-hvx.8.2). (Optional image g13, a tiny KR for three gammas, was tried and dropped.) Run from slideshow/talk:  python make_slide_figures.py   ->  figures/
Plain numpy/scipy/matplotlib, a few seconds. Geometry follows the paper (Section 1): an image f lives on [-1,1]^2 (unit disc),
a ray is {s*theta + t*theta_perp}, theta = (cos phi, sin phi), and R f(theta, s) is the integral of f along it.
Grey-scale images are saved 1 px per pixel; their colormap and range are listed in figures/scales.csv."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import map_coordinates
from scipy.special import erf
from skimage.data import shepp_logan_phantom
from skimage.transform import resize, radon, iradon

OUT = "figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 20, "mathtext.fontset": "cm", "axes.linewidth": 1.2})
ACCENT = "#3333b2"          # beamer Madrid structure colour
ORANGE = "#d95f02"
scales = ["file,colormap,lo,hi"]

def save_img(name, img, lo=None, hi=None, cmap="gray"):
    lo = float(img.min()) if lo is None else lo; hi = float(img.max()) if hi is None else hi
    plt.imsave(f"{OUT}/{name}", np.clip(img, lo, hi), cmap=cmap, vmin=lo, vmax=hi)
    scales.append(f"{name},{cmap},{lo:.4g},{hi:.4g}")

def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=False)
    plt.close(fig)

# ---------- phantom and our own line integrals (consistent with the drawn geometry) ----------
n = 256
f = resize(shepp_logan_phantom(), (n, n), anti_aliasing=True)

def sample(img, X, Y):
    """img on [-1,1]^2 (row 0 = top), evaluated at points (X, Y) by linear interpolation, 0 outside."""
    m = img.shape[0]
    return map_coordinates(img, [(1 - Y) / 2 * (m - 1), (X + 1) / 2 * (m - 1)], order=1, cval=0.0)

def projection(img, phi, s, nt=400):
    """R f(theta_phi, s) for detector positions s: integral along t of f(s theta + t theta_perp)."""
    th = np.array([np.cos(phi), np.sin(phi)]); tp = np.array([-np.sin(phi), np.cos(phi)])
    t = np.linspace(-1.42, 1.42, nt); S, T = np.meshgrid(s, t, indexing="ij")
    vals = sample(img, S * th[0] + T * tp[0], S * th[1] + T * tp[1])
    return vals.sum(1) * (t[1] - t[0])

s_det = np.linspace(-1, 1, 256)
phis = np.deg2rad(np.arange(180))
sino = np.stack([projection(f, p, s_det) for p in phis], axis=1)          # rows: s, columns: phi

# ---------- g1: building the sinogram ----------
def shadow_panel(ax, phi, prof, pmax, nrays=9):
    th = np.array([np.cos(phi), np.sin(phi)]); tp = np.array([-np.sin(phi), np.cos(phi)])
    ax.imshow(f, cmap="gray", extent=(-1, 1, -1, 1), vmin=0, vmax=1)
    for s in np.linspace(-0.85, 0.85, nrays):                              # rays, travelling along +theta_perp
        a, b = s * th - 1.25 * tp, s * th + 1.2 * tp
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4, alpha=0.75))
    d0, d1 = -1.05 * th + 1.3 * tp, 1.05 * th + 1.3 * tp                    # detector
    ax.plot([d0[0], d1[0]], [d0[1], d1[1]], color="k", lw=3)
    curve = s_det[:, None] * th + (1.3 + 0.5 * prof / pmax)[:, None] * tp
    ax.fill(np.r_[curve[:, 0], d1[0], d0[0]], np.r_[curve[:, 1], d1[1], d0[1]], color=ACCENT, alpha=0.35, lw=0)
    ax.plot(curve[:, 0], curve[:, 1], color=ACCENT, lw=2.5)
    pts = np.vstack([curve, [d0, d1], [s * th - 1.25 * tp for s in (-0.85, 0.85)], [[-1, -1], [1, 1]]])
    lo, hi = pts.min(0) - 0.08, pts.max(0) + 0.08
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.axis("off")

build_deg = [20, 75, 135]
pmax = sino.max()
for k, deg in enumerate(build_deg, 1):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    shadow_panel(a1, np.deg2rad(deg), sino[:, deg], pmax)
    part = np.full_like(sino, np.nan); part[:, :deg + 1] = sino[:, :deg + 1]
    a2.imshow(part, cmap="gray", aspect="auto", extent=(0, 180, -1, 1), vmin=0, vmax=pmax)
    a2.set_facecolor("white"); a2.axvline(deg, color=ACCENT, lw=3)
    a2.set_xlabel(r"angle $\phi$ (degrees)"); a2.set_ylabel(r"detector $s$")
    a2.set_xticks([0, 45, 90, 135, 180]); a2.set_yticks([-1, 0, 1]); a2.set_xlim(0, 180)
    fig.tight_layout(); save_fig(fig, f"sino_build_{k}.png")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
a1.imshow(f, cmap="gray", extent=(-1, 1, -1, 1)); a1.axis("off")
a2.imshow(sino, cmap="gray", aspect="auto", extent=(0, 180, -1, 1), vmin=0, vmax=pmax)
for deg in build_deg:
    a2.axvline(deg, color=ACCENT, lw=2, ls="--")
a2.set_xlabel(r"angle $\phi$ (degrees)"); a2.set_ylabel(r"detector $s$"); a2.set_xticks([0, 45, 90, 135, 180]); a2.set_yticks([-1, 0, 1])
fig.tight_layout(); save_fig(fig, "sino_build_full.png")

# ---------- g2, g3: backprojection and FBP with 1, 4, 16, 180 angles (skimage, internally consistent) ----------
th_all = np.arange(180.0)
sk_sino = radon(f, th_all)
for na in [1, 4, 16, 180]:
    idx = (np.arange(na) * (180 // na) + (30 if na == 1 else 0)) % 180
    bp = iradon(sk_sino[:, idx], th_all[idx], filter_name=None)
    fb = iradon(sk_sino[:, idx], th_all[idx], filter_name="ramp")
    disc = (np.hypot(*np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))) <= 1)
    save_img(f"bp_{na}.png", np.where(disc, bp, bp[disc].min()))
    lo, hi = (0.0, 1.0) if na == 180 else tuple(np.percentile(fb[disc], [1, 99.5]))
    save_img(f"fbp_{na}.png", np.where(disc, fb, lo), lo, hi)

# ---------- g4: ramp and windowed ramps ----------
u = np.linspace(-1.25, 1.25, 1001); inside = np.abs(u) <= 1
wins = {"ramp $|\\sigma|$": np.ones_like(u), "Shepp–Logan": np.sinc(u / 2), "cosine": np.cos(np.pi * u / 2),
        "Hamming": 0.54 + 0.46 * np.cos(np.pi * u), "Hann": 0.5 * (1 + np.cos(np.pi * u))}
fig, ax = plt.subplots(figsize=(6.4, 4.3))
cols = ["k", "#1b9e77", "#7570b3", "#e7298a", ORANGE]
for (name, A), c in zip(wins.items(), cols):
    y = np.abs(u) * A * inside if name != "ramp $|\\sigma|$" else np.abs(u)
    ax.plot(u, y, color=c, lw=3 if c == "k" else 2.5, ls="--" if c == "k" else "-", label=name)
ax.axvline(1, color="0.6", lw=1, ls=":"); ax.axvline(-1, color="0.6", lw=1, ls=":")
ax.set_xlabel(r"frequency $\sigma/\sigma_c$"); ax.set_ylabel("filter"); ax.set_ylim(0, 1.25); ax.set_xlim(-1.25, 1.25)
ax.legend(frameon=False, fontsize=15, loc="upper center", ncol=2, handlelength=1.5, columnspacing=1.0)
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, "filters.png")

# ---------- g5: one projection before and after ramp filtering ----------
p = sino[:, 75]; m = len(p); pad = 4 * m
freq = np.fft.fftfreq(pad, d=s_det[1] - s_det[0])
q = np.real(np.fft.ifft(np.fft.fft(p, pad) * np.abs(freq)))[:m]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.2, 4.2), sharex=True)
a1.plot(s_det, p, color=ACCENT, lw=3); a1.fill_between(s_det, p, color=ACCENT, alpha=0.25)
a1.set_ylabel(r"$\mathscr{R}_\theta f$")
a2.plot(s_det, q, color=ORANGE, lw=2.5); a2.axhline(0, color="0.5", lw=1)
a2.fill_between(s_det, q, where=q < 0, color=ORANGE, alpha=0.3)
a2.set_ylabel("filtered"); a2.set_xlabel(r"detector $s$"); a2.set_xticks([-1, 0, 1])
for a in (a1, a2):
    a.set_yticks([]); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); save_fig(fig, "profile_filtered.png")

# ---------- g6: Fourier slice picture ----------
phi6 = np.deg2rad(75)
F = np.fft.fftshift(np.abs(np.fft.fft2(np.pad(f, n // 2))))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.8))
shadow_panel(a1, phi6, sino[:, 75], pmax, nrays=7)
L = np.log1p(F); c0 = L.shape[0] // 2; w = L.shape[0] // 4
a2.imshow(L[c0 - w:c0 + w, c0 - w:c0 + w], cmap="gray", extent=(-1, 1, -1, 1), vmin=0, vmax=np.percentile(L, 99.95))
th6 = np.array([np.cos(phi6), np.sin(phi6)])
a2.plot([-th6[0], th6[0]], [-th6[1], th6[1]], color=ACCENT, lw=4)
a2.annotate(r"$\sigma\theta$", xy=0.75 * th6, xytext=0.75 * th6 + np.array([0.18, -0.02]), color="w", fontsize=24)
a2.set_xticks([]); a2.set_yticks([]); a2.set_xlabel(r"$\mathcal{F}_2 f$ (log scale)")
fig.tight_layout(); save_fig(fig, "fourier_slice.png")

# ---------- g7: what one ray puts into the image (L2 stripe vs kernel ridge, eq. (generator)) ----------
G = 400; gx = np.linspace(-1, 1, G); X, Y = np.meshgrid(gx, gx[::-1]); D = np.hypot(X, Y) <= 1
phi7, x7 = np.deg2rad(60), 0.3
th7 = np.array([np.cos(phi7), np.sin(phi7)]); tp7 = np.array([-np.sin(phi7), np.cos(phi7)])
a7 = x7 * th7; h7 = np.sqrt(1 - x7 ** 2)

def ridge(gam, a=a7, u=tp7, h=h7, Xg=X, Yg=Y):
    t0 = (Xg - a[0]) * u[0] + (Yg - a[1]) * u[1]
    rho2 = (Xg - a[0]) ** 2 + (Yg - a[1]) ** 2 - t0 ** 2
    return np.exp(-gam * rho2) * np.sqrt(np.pi) / (2 * np.sqrt(gam)) * (erf(np.sqrt(gam) * (h - t0)) + erf(np.sqrt(gam) * (h + t0)))

def disc_png(name, img, cmap="gray_r"):
    v = img / img[D].max()
    rgba = plt.get_cmap(cmap)(np.clip(v, 0, 1)); rgba[~D] = 1.0
    ring = np.abs(np.hypot(X, Y) - 1) < 1.5 / G * 2; rgba[ring] = (0.35, 0.35, 0.35, 1)
    plt.imsave(f"{OUT}/{name}", rgba); scales.append(f"{name},{cmap} (normalised to max 1),0,1")

dist = np.abs((X - a7[0]) * th7[0] + (Y - a7[1]) * th7[1])
disc_png("generator_L2.png", (dist < 0.02).astype(float) * D)
gammas = {"g1": 10.0, "g2": 60.0, "g3": 400.0}
for key, gam in gammas.items():
    disc_png(f"generator_kernel_{key}.png", ridge(gam) * D)

# ---------- g8: rays and the kernel between one point on each (labels placed away from everything else) ----------
def two_rays(rays, labels, fname, k_below=False, k_pos=None):
    """rays: [(phi, x, t)] (direction angle phi of theta, offset x, position t of the marked point along the ray)."""
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=2, color="0.3"))
    pts, norms = [], []
    for (ph, xx, tt), c in zip(rays, [ACCENT, ORANGE]):
        th = np.array([np.cos(ph), np.sin(ph)]); tp = np.array([-np.sin(ph), np.cos(ph)]); h = np.sqrt(1 - xx ** 2)
        e0, e1 = xx * th - h * tp, xx * th + h * tp
        ax.plot([e0[0], e1[0]], [e0[1], e1[1]], color=c, lw=4, solid_capstyle="round")
        zp = xx * th + tt * tp; pts.append(zp); norms.append(th)
        ax.plot(*zp, "o", color=c, ms=12, zorder=5)
    for k, ((ph, xx, tt), c, lab) in enumerate(zip(rays, [ACCENT, ORANGE], labels)):
        th = norms[k]; tp = np.array([-th[1], th[0]]); h = np.sqrt(1 - xx ** 2)
        other = pts[1 - k]
        side = -np.sign(np.dot(other - pts[k], th)) or 1.0                   # normal side away from the other point
        zl = pts[k] + 0.2 * side * th
        ax.text(*zl, rf"$\mathbf{{z}}_{k + 1}$", fontsize=28, color=c, ha="center", va="center")
        e1 = xx * th + h * tp; out = e1 / np.linalg.norm(e1)
        ax.text(*(e1 + 0.3 * out), lab, fontsize=22, color=c, ha="center", va="center")
    ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], ls=":", lw=2.5, color="k")
    mid = (pts[0] + pts[1]) / 2; d = pts[1] - pts[0]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    if (nrm[1] < 0) != k_below: nrm = -nrm
    ax.text(*(mid + 0.26 * nrm if k_pos is None else k_pos), r"$K(\mathbf{z}_1,\mathbf{z}_2)$", fontsize=26, ha="center", va="center")
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.axis("off")
    save_fig(fig, fname)

two_rays([(np.deg2rad(20), 0.4, -0.55), (np.deg2rad(115), -0.25, 0.5)],
         [r"$(R_1,\mathbf{x}_1)$", r"$(R_2,\mathbf{x}_2)$"], "two_rays.pdf", k_below=True)             # crossing rays (Gram entry)
two_rays([(np.deg2rad(0), -0.55, -0.15), (np.deg2rad(0), 0.55, 0.15)],
         [r"ray $\mathbf{x}_1$", r"ray $\mathbf{x}_2$"], "two_rays_parallel.pdf", k_pos=(0.0, 0.32))          # same R (induced kernel)

# ---------- g9: Gram matrix, 8 angles x 16 detectors, Gaussian kernel (1-D quadrature of the closed-form generator) ----------
def ray_list(n_ang, n_det):
    phs = np.arange(n_ang) * np.pi / n_ang
    xs = (np.arange(n_det) + 0.5) / n_det * 2 - 1
    return [(ph, x) for ph in phs for x in xs]

def gram(rays, gam, nq=60):
    """w_{k,l} = integral over ray k of the backprojected generator of ray l (eq. (gram) = eq. (generator) integrated)."""
    gl_t, gl_w = np.polynomial.legendre.leggauss(nq)
    P, Wq = [], []
    for ph, x in rays:
        th = np.array([np.cos(ph), np.sin(ph)]); tp = np.array([-np.sin(ph), np.cos(ph)]); h = np.sqrt(1 - x ** 2)
        P.append(x * th + np.outer(gl_t * h, tp)); Wq.append(gl_w * h)
    P = np.array(P); Wq = np.array(Wq)                                          # (nr, nq, 2), (nr, nq)
    Wm = np.empty((len(rays), len(rays)))
    for l, (ph, x) in enumerate(rays):
        th = np.array([np.cos(ph), np.sin(ph)]); tp = np.array([-np.sin(ph), np.cos(ph)]); h = np.sqrt(1 - x ** 2)
        g = ridge(gam, a=x * th, u=tp, h=h, Xg=P[..., 0], Yg=P[..., 1])           # generator l at all quadrature points
        Wm[:, l] = (g * Wq).sum(1)
    return (Wm + Wm.T) / 2

Wg = gram(ray_list(8, 16), gam=32.0)
fig, ax = plt.subplots(figsize=(6.4, 6.4))
ax.imshow(Wg, cmap="viridis", interpolation="nearest")
for b in range(1, 8):
    ax.axhline(b * 16 - 0.5, color="w", lw=0.8); ax.axvline(b * 16 - 0.5, color="w", lw=0.8)
ax.set_xticks([7.5, 63.5, 119.5]); ax.set_xticklabels([r"$R_1$", r"$\cdots$", r"$R_8$"])
ax.set_yticks([7.5, 63.5, 119.5]); ax.set_yticklabels([r"$R_1$", r"$\vdots$", r"$R_8$"])
ax.tick_params(length=0, labelsize=30)
save_fig(fig, "gram.png")

# ---------- g11: cross-validation folds of projection angles (30 angles, 3 folds) ----------
na = 30; cols_idx = np.arange(na) * 6
sub = sino[:, cols_idx] / pmax
fold_cols = ["#1b9e77", ORANGE, ACCENT]
for name, held in [("cv_folds.png", None), ("cv_holdout.png", 0)]:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.imshow(sub, cmap="gray", aspect="auto", extent=(0, 180, -1, 1), interpolation="nearest", vmin=0, vmax=1)
    for j in range(na):
        x0, k = j * 6, j % 3
        ax.add_patch(plt.Rectangle((x0, 1.02), 6, 0.16, color=fold_cols[k], clip_on=False, lw=0))
        if k == held:
            ax.add_patch(plt.Rectangle((x0, -1), 6, 2, color="white", alpha=0.85, lw=0))
            ax.add_patch(plt.Rectangle((x0, -1), 6, 2, fill=False, hatch="//", edgecolor=fold_cols[k], lw=0))
    ax.set_xlabel(r"angle $\phi$ (degrees)"); ax.set_ylabel(r"detector $s$")
    ax.set_xticks([0, 45, 90, 135, 180]); ax.set_yticks([-1, 0, 1]); ax.set_ylim(-1, 1)
    save_fig(fig, name)

with open(f"{OUT}/scales.csv", "w") as fh:
    fh.writelines(s + "\n" for s in scales)
print("done:", sorted(os.listdir(OUT)))
