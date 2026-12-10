"""
Oracle (best-case) Wiener FBP baselines, plus FBP evaluated directly on any image grid.
Extends fbp_windows.py / fbp_advanced.py, which stay unchanged.  bd blkMgc-dc6.5.

Conventions (as fbp_windows / KRRays): sinogram rows = detectors x_j = -1 + j/(M/2) (j = 0..M-1), columns = angles; values in
detector-pixel units (line integral * M/2); the ray (theta, x) is {z : cos(theta) z_x - sin(theta) z_y = x}; images are
indexed [row = z_y, col = z_x].

"Oracle" = uses the TRUE noiseless sinogram and the TRUE per-ray noise variance, which a real scanner does not have, so these
are upper bounds on what Wiener-type FBP can do:
  * oracle_wiener_fbp  : per-angle spectral Wiener filter  H_k(f) = ramp(f) * S_k(f) / (S_k(f) + N_k),
                         S_k = |FFT(true projection k)|^2, N_k = sum_j Var(noise_jk) (flat: independent noise, unnormalized DFT).
                         Per angle, this is the minimum-MSE linear shift-invariant filter (Wiener 1949).
  * oracle_local_wiener: spatially adaptive (Lee 1980) filter on the sinogram, with the TRUE local signal variance and the TRUE
                         per-ray noise variance (heteroscedastic), followed by a windowed FBP.
"""
import numpy as np
from numpy.fft import fft, ifft
from scipy.ndimage import uniform_filter1d
import fbp_windows as fw


def _pad(sino):
    s = fw._circle_to_square(np.asarray(sino, dtype=float))
    L = s.shape[0]
    P = max(64, int(2 ** np.ceil(np.log2(2 * L))))
    return np.pad(s, ((0, P - L), (0, 0))), L, P


def _filter(sino, H):
    """Filter every projection with frequency response H (shape (P,) or (P, n_angles))."""
    img, L, P = _pad(sino)
    H = H if np.ndim(H) == 2 else np.asarray(H)[:, None]
    return np.real(ifft(fft(img, axis=0) * H, axis=0))[:L, :], L


def backproject(q, L, theta_deg, M, grid, angle_weights=True):
    """Backproject filtered projections q (L x n_angles) onto the tensor grid `grid` x `grid` (KR units, [-1, 1])."""
    theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
    zy, zx = np.meshgrid(grid, grid, indexing="ij")
    x = np.arange(L) - L // 2
    w = fw._angle_weights(theta) / 2 if angle_weights else np.full(len(theta), np.pi / (2 * len(theta)))
    rec = np.zeros(zx.shape)
    for k, th in enumerate(theta):
        t = (np.cos(th) * zx - np.sin(th) * zy) * (M / 2)
        rec += w[k] * np.interp(t, x, q[:, k], left=0, right=0)
    rec[zx ** 2 + zy ** 2 > 1] = 0.0
    return rec


def window_fbp(sino, theta_deg, grid, window="ramp", cutoff=1.0):
    """Windowed FBP (fbp_windows' filters) evaluated on an arbitrary grid."""
    M = np.shape(sino)[0]
    _, _, P = _pad(sino)
    q, L = _filter(sino, fw._ramp(P) * fw.window_response(P, window, cutoff))
    return backproject(q, L, theta_deg, M, grid)


def oracle_wiener_fbp(sino, clean, noise_var, theta_deg, grid):
    """Per-angle spectral Wiener FBP with the true signal spectrum and the true noise power (see module docstring)."""
    M = np.shape(sino)[0]
    cimg, _, P = _pad(clean)
    S = np.abs(fft(cimg, axis=0)) ** 2                       # (P, n_angles)
    Nk = np.sum(np.asarray(noise_var, dtype=float), axis=0)  # (n_angles,)
    G = S / np.maximum(S + Nk[None, :], 1e-300)
    q, L = _filter(sino, fw._ramp(P)[:, None] * G)
    return backproject(q, L, theta_deg, M, grid)


def oracle_local_wiener(sino, clean, noise_var, win=5):
    """Lee filter along the detector of each projection with the true local signal variance and true per-ray noise variance:
    p~ = mu + s2 / (s2 + v) * (y - mu),  mu = local mean of the data,  s2 = local variance of the TRUE projection."""
    y = np.asarray(sino, dtype=float); c = np.asarray(clean, dtype=float)
    mu = uniform_filter1d(y, win, axis=0, mode="nearest")
    cm = uniform_filter1d(c, win, axis=0, mode="nearest")
    s2 = np.maximum(uniform_filter1d(c ** 2, win, axis=0, mode="nearest") - cm ** 2, 0.0)
    v = np.asarray(noise_var, dtype=float)
    return mu + s2 / np.maximum(s2 + v, 1e-300) * (y - mu)
