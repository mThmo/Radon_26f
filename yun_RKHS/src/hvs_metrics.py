"""
HVS-based full-reference image quality metrics (project-wide, bd blkMgc: metrics task):
PSNR-HVS and UQI-HVS of Egiazarian, Astola, Ponomarenko, Lukin, Battisti, Carli, "A new full-reference quality metrics
based on HVS" (papers/Egiazarian-referencequalitymetricsbasedonhvs.pdf), plus plain PSNR and UQI.

    metrics(ref, img, mask=None) -> dict(relerr, mse, psnr, psnr_h, psnr_hvs, uqi, uqi_hvs)

Conventions for our (non 8-bit) images:
  * Both images are mapped to the 8-bit scale by the REFERENCE range: x -> 255 (x - min ref) / (max ref - min ref), so the
    peak 255 in PSNR means "the full intensity range of the true image". Values are not clipped.
  * mask (e.g. the unit disc): outside it the test image is replaced by the reference (zero error there), so blocks/windows
    may straddle the boundary.
PSNR-H  = 10 log10(255^2 / MSE_H),  MSE_H = K sum_{i,j} sum_{m,n} ((X_ij[m,n] - X^e_ij[m,n]) T_c[m,n])^2,  K = 1/((I-7)(J-7) 64),
          X_ij = orthonormal 8x8 DCT-II of the block with upper-left corner (i, j) (all overlapping blocks), T_c = Table 1
          (JPEG-quantization-based correcting factors; sum T_c^2/64 = 1, so MSE_H = MSE for white errors).
PSNR-HVS = max(PSNR-H(ref, img), PSNR-H(ref, img')), img' = img with the local mean shift removed and contrast stretched to
          the reference in scanning 64x64 windows (paper Fig. 1; here non-overlapping tiles: img' = mu_r + (img - mu_i) s_r/s_i).
UQI      = Wang & Bovik (2002) Q = 4 s_xy mu_x mu_y / ((s_x^2 + s_y^2)(mu_x^2 + mu_y^2)), averaged over 8x8 sliding windows
          (Q = 1 where the denominator vanishes).
UQI-HVS  = 0.5779 U_LL + 0.1582 U_HL + 0.1707 U_LH + 0.0932 U_HH, U_* = UQI of the subbands of a one-level CDF 9/7 DWT
          (JPEG2000 "wavelet 9/7", lifting, symmetric extension). LH = vertical high-pass (horizontal edges), HL = horizontal.
"""
import numpy as np
from scipy.fft import dctn
from scipy.ndimage import uniform_filter
from numpy.lib.stride_tricks import sliding_window_view

TC = np.array([
    [1.6084, 2.3396, 2.5735, 1.6084, 1.0723, 0.6434, 0.5046, 0.4219],
    [2.1446, 2.1446, 1.8382, 1.3545, 0.9898, 0.4437, 0.4289, 0.4679],
    [1.8382, 1.9796, 1.6084, 1.0723, 0.6434, 0.4515, 0.3730, 0.4596],
    [1.8382, 1.5138, 1.1698, 0.8874, 0.5046, 0.2958, 0.3217, 0.4151],
    [1.4297, 1.1698, 0.6955, 0.4596, 0.3785, 0.2361, 0.2499, 0.3342],
    [1.0723, 0.7353, 0.4679, 0.4021, 0.3177, 0.2475, 0.2277, 0.2797],
    [0.5252, 0.4021, 0.3299, 0.2958, 0.2499, 0.2127, 0.2145, 0.2548],
    [0.3574, 0.2797, 0.2709, 0.2626, 0.2298, 0.2574, 0.2499, 0.2600]])
UQI_HVS_W = dict(LL=0.5779, HL=0.1582, LH=0.1707, HH=0.0932)


def _prep(ref, img, mask):
    ref = np.asarray(ref, dtype=float); img = np.asarray(img, dtype=float)
    if mask is not None:
        img = np.where(mask, img, ref)
    lo, hi = ref.min(), ref.max()
    s = 255.0 / (hi - lo) if hi > lo else 1.0
    return (ref - lo) * s, (img - lo) * s


def mse_h(ref8, img8):
    """MSE_H over all overlapping 8x8 blocks (memory-light: loop over the 64 in-block offsets is avoided by row chunks)."""
    d = img8 - ref8                                      # DCT is linear: DCT(img) - DCT(ref) = DCT(d)
    B = sliding_window_view(d, (8, 8))[:-1, :-1]         # (I-7, J-7, 8, 8) blocks with corners i = 0..I-8 (paper: I-7 blocks)
    tot = 0.0
    for r in range(0, B.shape[0], 32):
        X = dctn(B[r:r + 32], type=2, norm="ortho", axes=(-2, -1))
        tot += np.sum((X * TC) ** 2)
    return tot / (B.shape[0] * B.shape[1] * 64)


def psnr_from(m):
    return np.inf if m <= 0 else 10 * np.log10(255.0 ** 2 / m)


def _mean_contrast_correct(ref8, img8, win=64):
    out = img8.copy(); I, J = img8.shape
    for a in range(0, I, win):
        for b in range(0, J, win):
            r = ref8[a:a + win, b:b + win]; x = img8[a:a + win, b:b + win]
            sx = x.std()
            out[a:a + win, b:b + win] = r.mean() + ((x - x.mean()) * (r.std() / sx) if sx > 0 else 0.0)
    return out


def uqi(x, y, win=8):
    mx = uniform_filter(x, win); my = uniform_filter(y, win)
    sxx = uniform_filter(x * x, win) - mx * mx; syy = uniform_filter(y * y, win) - my * my; sxy = uniform_filter(x * y, win) - mx * my
    h = win // 2; sl = (slice(h, -h + 1 or None),) * 2   # windows fully inside the image
    num = (4 * sxy * mx * my)[sl]; den = ((sxx + syy) * (mx * mx + my * my))[sl]
    small = den <= 1e-12 * max(np.abs(den).max(), 1e-300)
    q = np.where(small, 1.0, num / np.where(small, 1.0, den))
    return float(q.mean())


# CDF 9/7 lifting (JPEG2000 irreversible), symmetric extension; one level along one axis.
_A, _B, _G, _D, _K = -1.586134342059924, -0.052980118572961, 0.882911075530934, 0.443506852043971, 1.230174104914001


def _dwt97_axis(x, axis):
    x = np.moveaxis(np.asarray(x, dtype=float), axis, 0)
    if x.shape[0] % 2:
        x = np.concatenate([x, x[-2:-1]], axis=0)        # symmetric pad to even length
    s = x[0::2].copy(); d = x[1::2].copy()
    nxt = lambda v: np.concatenate([v[1:], v[-1:]], axis=0)   # v[k+1], symmetric at the end
    prv = lambda v: np.concatenate([v[:1], v[:-1]], axis=0)   # v[k-1], symmetric at the start
    d += _A * (s + nxt(s)); s += _B * (d + prv(d))
    d += _G * (s + nxt(s)); s += _D * (d + prv(d))
    s *= _K; d /= _K
    return np.moveaxis(s, 0, axis), np.moveaxis(d, 0, axis)


def dwt97(x):
    """One-level 2-D CDF 9/7 DWT -> dict(LL, HL, LH, HH). First index = rows (vertical), second = columns (horizontal)."""
    L, H = _dwt97_axis(x, 1)                             # horizontal filtering
    LL, LH = _dwt97_axis(L, 0)                           # vertical: low / high  (LH = horizontal-low, vertical-high)
    HL, HH = _dwt97_axis(H, 0)
    return dict(LL=LL, HL=HL, LH=LH, HH=HH)


def uqi_hvs(ref8, img8):
    R = dwt97(ref8); X = dwt97(img8)
    return float(sum(w * uqi(R[b], X[b]) for b, w in UQI_HVS_W.items()))


def metrics(ref, img, mask=None):
    ref = np.asarray(ref, dtype=float); img = np.asarray(img, dtype=float)
    m = np.ones(ref.shape, bool) if mask is None else np.asarray(mask, bool)
    relerr = float(np.linalg.norm((img - ref)[m]) / np.linalg.norm(ref[m]))
    r8, x8 = _prep(ref, img, mask)
    mse = float(np.mean((x8 - r8)[m] ** 2))
    ph = psnr_from(mse_h(r8, x8))
    ph2 = psnr_from(mse_h(r8, _mean_contrast_correct(r8, x8)))
    return dict(relerr=relerr, mse=mse, psnr=psnr_from(mse), psnr_h=ph, psnr_hvs=max(ph, ph2),
                uqi=uqi(r8, x8), uqi_hvs=uqi_hvs(r8, x8))
