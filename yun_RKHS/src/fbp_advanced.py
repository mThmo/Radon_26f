"""
More sophisticated FBP for the FBP-vs-KR comparison (extends fbp_windows.py, which stays unchanged).

Adds
  * windows 'blackman', 'parzen', 'lanczos' (in addition to ramp/shepp-logan/cosine/hamming/hann/gaussian)
  * 'wiener': a data-driven frequency response  H(f) = ramp(f) * max(S(f) - Nf, 0) / S(f)
        S(f) = mean over angles of |FFT of projection|^2   (signal+noise power),
        Nf   = noise power per frequency, estimated as the median of S over the top `tail` fraction of
               frequencies (where the signal is negligible) or supplied (`noise_power`).
    This is the classical minimum-MSE linear filter for additive white noise; it needs no ground truth.
  * `angle_weights` may be a bool or an array of quadrature weights (needed for limited-angle arcs, where the
    wrap-around trapezoid rule of the full circle is wrong).
  * vectorized backprojection (one interp per angle, no python loop over pixels).
Usage:  fa = pyimport("fbp_advanced");  rec = fa.advanced_fbp(sino_pixels, ang_deg; window="wiener")
"""
import numpy as np
from numpy.fft import fft, ifft, fftfreq
import fbp_windows as fw

WINDOWS = fw.WINDOWS + ("blackman", "parzen", "lanczos", "wiener")


def _extra_window(size, window, cutoff):
    f = np.abs(fftfreq(size))
    u = np.clip(f / (0.5 * cutoff), 0, None)
    inside = u <= 1
    if window == "blackman":
        w = 0.42 + 0.5 * np.cos(np.pi * u) + 0.08 * np.cos(2 * np.pi * u)
    elif window == "parzen":
        w = np.where(u <= 0.5, 1 - 6 * u ** 2 * (1 - u), 2 * (1 - u) ** 3)
    elif window == "lanczos":
        w = np.sinc(u)
    else:
        raise ValueError(window)
    return np.where(inside, w, 0.0)


def wiener_response(img_padded, tail=0.25, noise_power=None):
    """Wiener-type window on the FFT grid of the padded sinogram (columns = projections)."""
    P = img_padded.shape[0]
    S = np.mean(np.abs(fft(img_padded, axis=0)) ** 2, axis=1)
    f = np.abs(fftfreq(P))
    if noise_power is None:
        noise_power = np.median(S[f > 0.5 * (1 - tail)])
    return np.clip(S - noise_power, 0, None) / np.maximum(S, 1e-300)


def advanced_fbp(sino, theta_deg, window="wiener", cutoff=1.0, sigma=1.0, angle_weights=True,
                 tail=0.25, noise_power=None):
    sino = np.asarray(sino, dtype=float)
    theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
    M = sino.shape[0]
    s = fw._circle_to_square(sino)
    L = s.shape[0]
    P = max(64, int(2 ** np.ceil(np.log2(2 * L))))
    img = np.pad(s, ((0, P - L), (0, 0)))
    if window == "wiener":
        resp = wiener_response(img, tail, noise_power)
    elif window in ("blackman", "parzen", "lanczos"):
        resp = _extra_window(P, window, cutoff)
    else:
        resp = fw.window_response(P, window, cutoff, sigma)
    H = fw._ramp(P) * resp
    q = np.real(ifft(fft(img, axis=0) * H[:, None], axis=0))[:L, :]

    r = M // 2
    xpr, ypr = np.mgrid[:M, :M] - r
    x = np.arange(L) - L // 2
    if isinstance(angle_weights, (np.ndarray, list, tuple)):      # custom quadrature weights (e.g. limited arc)
        w = np.asarray(angle_weights, dtype=float) / 2
    elif angle_weights:                                           # trapezoid on the full circle of period pi
        w = fw._angle_weights(theta) / 2
    else:
        w = np.full(len(theta), np.pi / (2 * len(theta)))
    rec = np.zeros((M, M))
    for k, th in enumerate(theta):
        t = (ypr * np.cos(th) - xpr * np.sin(th)).ravel()
        rec += w[k] * np.interp(t, x, q[:, k], left=0, right=0).reshape(M, M)
    rec[(xpr ** 2 + ypr ** 2) > r ** 2] = 0.0
    return rec
