"""
Windowed filtered backprojection that mirrors skimage.transform.iradon (parallel beam, circle=True,
linear interpolation) but adds
  * extra windows: 'gaussian' (width sigma, in detector pixels) and a `cutoff` knob for the other windows
  * optional quadrature weights for irregular angle grids (iradon assumes equal spacing).

Usage from Julia (PyCall):
    sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), "src"); fw = pyimport("fbp_windows")
    rec = fw.windowed_fbp(sino_pixels, ang_deg; window="hann", cutoff=0.7, angle_weights=true)
`sino_pixels` is the skimage-style sinogram (detector index x angle, pixel units).
"""
import numpy as np
from numpy.fft import fft, ifft, fftfreq

WINDOWS = ("ramp", "shepp-logan", "cosine", "hamming", "hann", "gaussian")


def _circle_to_square(sino):
    # same padding as skimage's _sinogram_circle_to_square
    diagonal = int(np.ceil(np.sqrt(2) * sino.shape[0]))
    pad = diagonal - sino.shape[0]
    old_center = sino.shape[0] // 2
    new_center = diagonal // 2
    pad_before = new_center - old_center
    return np.pad(sino, ((pad_before, pad - pad_before), (0, 0)), mode="constant")


def _ramp(size):
    # Ram-Lak filter from its spatial-domain samples (Kak & Slaney eq. 61), as in skimage
    n = np.concatenate((np.arange(1, size / 2 + 1, 2, dtype=int),
                        np.arange(size / 2 - 1, 0, -2, dtype=int)))
    f = np.zeros(size)
    f[0] = 0.25
    f[1::2] = -1 / (np.pi * n) ** 2
    return 2 * np.real(fft(f))


def window_response(size, window="ramp", cutoff=1.0, sigma=1.0):
    """Window W(f) on the FFT grid of length `size` (f in cycles/pixel, Nyquist = 0.5).
    cutoff in (0,1]: fraction of Nyquist at which the window reaches zero (windows other than gaussian).
    sigma: gaussian std in detector pixels (spatial domain), W(f) = exp(-2 pi^2 sigma^2 f^2)."""
    f = np.abs(fftfreq(size))
    if window == "ramp":
        return np.ones(size)
    if window == "gaussian":
        return np.exp(-2 * (np.pi * sigma * f) ** 2)
    u = np.clip(f / (0.5 * cutoff), 0, None)     # u = 1 at the cutoff
    inside = u <= 1
    if window == "shepp-logan":
        w = np.sinc(u / 2)                         # sin(pi u/2)/(pi u/2); u=1 -> 2/pi (as skimage at Nyquist)
    elif window == "cosine":
        w = np.cos(np.pi * u / 2)
    elif window == "hamming":
        w = 0.54 + 0.46 * np.cos(np.pi * u)
    elif window == "hann":
        w = 0.5 * (1 + np.cos(np.pi * u))
    else:
        raise ValueError(f"unknown window {window!r}; choose from {WINDOWS}")
    return np.where(inside, w, 0.0)


def _angle_weights(theta_rad):
    """Trapezoid quadrature weights for angles on a circle of period pi (uniform grid -> pi/N each)."""
    order = np.argsort(theta_rad)
    th = theta_rad[order]
    nxt = np.roll(th, -1); nxt[-1] += np.pi
    prv = np.roll(th, 1);  prv[0] -= np.pi
    gap = 0.5 * (nxt - prv)
    w = np.empty_like(gap)
    w[order] = gap
    return w


def windowed_fbp(sino, theta_deg, window="ramp", cutoff=1.0, sigma=1.0, angle_weights=False):
    sino = np.asarray(sino, dtype=float)
    theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
    M = sino.shape[0]
    out = M
    s = _circle_to_square(sino)
    L = s.shape[0]
    P = max(64, int(2 ** np.ceil(np.log2(2 * L))))
    img = np.pad(s, ((0, P - L), (0, 0)))
    H = _ramp(P) * window_response(P, window, cutoff, sigma)
    q = np.real(ifft(fft(img, axis=0) * H[:, None], axis=0))[:L, :]

    r = out // 2
    xpr, ypr = np.mgrid[:out, :out] - r
    x = np.arange(L) - L // 2
    w = _angle_weights(theta) / 2 if angle_weights else np.full(len(theta), np.pi / (2 * len(theta)))
    rec = np.zeros((out, out))
    for k, th in enumerate(theta):
        t = ypr * np.cos(th) - xpr * np.sin(th)
        rec += w[k] * np.interp(t, x, q[:, k], left=0, right=0)
    rec[(xpr ** 2 + ypr ** 2) > r ** 2] = 0.0
    return rec
