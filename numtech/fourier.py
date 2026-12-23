r"""Fourier approximation (Lectures 18–19, Chapra Ch. 19).

Least-squares fit of a sinusoid, continuous Fourier series (real and complex form)
with numerically integrated coefficients, line spectra, periodic extension, the
discrete Fourier transform (naive :math:`O(N^2)` implementation, compared with the FFT
in the lectures) and sampling information.

Amplitude convention of the lectures: the DFT is rescaled by :math:`2/N`, so that a
cosine of amplitude 1 gives the value 1 at its frequency bin (and at its mirror bin).
"""
from __future__ import annotations

import math

import numpy as np

from .errors import InputError

__all__ = [
    "sinusoid_coefficients", "sinusoid_amplitude_phase", "make_periodic", "fourier_coefficients",
    "fourier_coefficients_complex", "fourier_series", "line_spectra",
    "sampling_info", "dft_frequencies", "dft", "idft", "signal_from_spectrum",
]

__lectures__ = {name: [18] for name in __all__}
__lectures__.update({name: [19] for name in ("make_periodic", "sampling_info", "dft_frequencies", "dft",
                                             "idft", "signal_from_spectrum")})
__lectures__.update({"fourier_coefficients": [18, 19], "line_spectra": [18, 19]})


def sinusoid_coefficients(t, y, omega0: float):
    r"""Least-squares :math:`A_0, A_1, B_1` of :math:`y = A_0 + A_1\cos\omega_0t + B_1\sin\omega_0t`
    for **equally spaced** data covering whole periods (Eqs. 19.14–19.16):

    .. math:: A_0 = \frac{\sum y}{N},\quad A_1 = \frac2N\sum y\cos\omega_0t,\quad B_1 = \frac2N\sum y\sin\omega_0t

    Examples
    --------
    >>> t = np.arange(10) * 0.15
    >>> y = [2.2, 1.595, 1.031, 0.722, 0.786, 1.2, 1.805, 2.369, 2.678, 2.614]
    >>> [round(v, 4) for v in sinusoid_coefficients(t, y, 4.189)]
    [1.7, 0.5003, -0.8661]
    """
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    n = t.size
    return (float(y.sum() / n), float(2 / n * np.sum(y * np.cos(omega0 * t))),
            float(2 / n * np.sum(y * np.sin(omega0 * t))))


def sinusoid_amplitude_phase(A1: float, B1: float):
    r"""Amplitude and phase of :math:`A_1\cos\omega t + B_1\sin\omega t = C_1\cos(\omega t + \theta)`:
    :math:`C_1 = \sqrt{A_1^2 + B_1^2}`, :math:`\theta = \arctan(-B_1/A_1)` (+π if :math:`A_1 < 0`)."""
    c1 = math.hypot(A1, B1)
    theta = math.atan2(-B1, A1)
    return c1, theta


def make_periodic(f, T: float):
    """Periodic extension of ``f`` defined on [−T/2, T/2): ``g(t) = f(mod(t + T/2, T) − T/2)``."""
    def g(t):
        t = np.asarray(t, dtype=float)
        return f(np.mod(t + T / 2, T) - T / 2)
    return g


def _integrate(values, h):
    """Composite Simpson rule on an odd number of equally spaced values."""
    return h / 3 * (values[0] + values[-1] + 4 * values[1:-1:2].sum() + 2 * values[2:-1:2].sum())


def fourier_coefficients(f, n_terms: int, T: float, t0: float = 0.0, n_points: int = 4001):
    r"""Coefficients of the Fourier series of a ``T``-periodic function (Eqs. 19.18–19.20):

    .. math:: a_0 = \frac1T\int_0^T f\,dt,\quad a_k = \frac2T\int_0^T f\cos(k\omega_0t)\,dt,\quad
              b_k = \frac2T\int_0^T f\sin(k\omega_0t)\,dt

    The integrals are evaluated numerically (composite Simpson rule on ``n_points`` nodes over
    ``[t0, t0 + T]``; ``f`` must accept NumPy arrays). Returns ``(a0, a, b)``.

    Examples
    --------
    >>> sq = lambda t: np.where(np.mod(t + 0.25, 1) < 0.5, 1.0, -1.0)    # even square wave
    >>> a0, a, b = fourier_coefficients(sq, 3, 1.0, n_points=20001)
    >>> round(float(a[0]), 3), round(float(a[2]), 3), round(float(abs(b).max()), 3)
    (1.273, -0.424, 0.0)
    """
    if n_points % 2 == 0:
        n_points += 1
    t = np.linspace(t0, t0 + T, n_points)
    h = T / (n_points - 1)
    ft = np.asarray(f(t), dtype=float) * np.ones_like(t)
    w0 = 2 * np.pi / T
    a0 = _integrate(ft, h) / T
    a = np.array([2 / T * _integrate(ft * np.cos(k * w0 * t), h) for k in range(1, n_terms + 1)])
    b = np.array([2 / T * _integrate(ft * np.sin(k * w0 * t), h) for k in range(1, n_terms + 1)])
    return float(a0), a, b


def fourier_coefficients_complex(f, n_terms: int, T: float, n_points: int = 4001):
    r"""Complex coefficients :math:`\tilde c_k = \frac1T\int_{-T/2}^{T/2} f(t)e^{-ik\omega_0t}dt`, k = 1…n (Eq. 19.22)."""
    if n_points % 2 == 0:
        n_points += 1
    t = np.linspace(-T / 2, T / 2, n_points)
    h = T / (n_points - 1)
    ft = np.asarray(f(t), dtype=float) * np.ones_like(t)
    w0 = 2 * np.pi / T
    return np.array([(_integrate(ft * np.cos(k * w0 * t), h) - 1j * _integrate(ft * np.sin(k * w0 * t), h)) / T
                     for k in range(1, n_terms + 1)])


def fourier_series(T: float, a0: float, a, b, n_terms: int | None = None):
    r"""The truncated Fourier series :math:`a_0 + \sum_{k=1}^{n}[a_k\cos k\omega_0t + b_k\sin k\omega_0t]` as a function."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a) if n_terms is None else int(n_terms)
    w0 = 2 * np.pi / T

    def s(t):
        t = np.asarray(t, dtype=float)
        out = np.full_like(t, a0)
        for k in range(1, n + 1):
            out = out + a[k - 1] * np.cos(k * w0 * t) + b[k - 1] * np.sin(k * w0 * t)
        return out
    return s


def line_spectra(a, b, T: float):
    r"""Frequencies :math:`f_k = k/T`, amplitudes :math:`\sqrt{a_k^2 + b_k^2}` and phases of the harmonics."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    k = np.arange(1, a.size + 1)
    return k / T, np.hypot(a, b), np.arctan2(-b, a)


def sampling_info(tn: float, N: int) -> dict:
    r"""Sampling quantities for a record of duration ``tn`` divided into ``N`` intervals:
    :math:`\Delta t = t_n/N`, :math:`f_s = 1/\Delta t`, Nyquist :math:`f_{max} = f_s/2`, :math:`f_{min} = 1/t_n`.

    Examples
    --------
    >>> sampling_info(0.1, 100)
    {'tn': 0.1, 'N': 100, 'dt': 0.001, 'fs': 1000.0, 'fmax': 500.0, 'fmin': 10.0}
    """
    dt = tn / N
    return {"tn": tn, "N": N, "dt": dt, "fs": 1 / dt, "fmax": 1 / (2 * dt), "fmin": 1 / tn}


def dft_frequencies(n_samples: int, dt: float):
    """Frequency of each DFT bin for ``n_samples`` samples spaced ``dt`` (negative = mirror bins).

    Examples
    --------
    >>> dft_frequencies(10, 0.1).tolist()
    [0.0, 1.0, 2.0, 3.0, 4.0, -5.0, -4.0, -3.0, -2.0, -1.0]
    """
    return np.fft.fftfreq(int(n_samples), dt)


def dft(samples):
    r"""Naive discrete Fourier transform, rescaled by :math:`2/N` (Eq. 19.27):
    :math:`F_k = \frac2N\sum_{n=0}^{N-1} f_n e^{-ik\omega_0 n}`, :math:`\omega_0 = 2\pi/N`.

    :math:`O(N^2)` operations – compare with :func:`numpy.fft.fft` (FFT, :math:`O(N\log N)`).

    Examples
    --------
    >>> f = np.cos(2 * np.pi * 12.5 * 0.01 * np.arange(16))
    >>> np.round(np.abs(dft(f)), 10).tolist()[:4]
    [0.0, 0.0, 1.0, 0.0]
    """
    f = np.asarray(samples, dtype=complex)
    N = f.size
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return 2 / N * (W @ f)


def idft(F):
    r"""Inverse of :func:`dft`: :math:`f_n = \frac N2\cdot\frac1N\sum_k F_k e^{ik\omega_0n}`."""
    F = np.asarray(F, dtype=complex)
    N = F.size
    n = np.arange(N)
    W = np.exp(2j * np.pi * np.outer(n, n) / N)
    return 0.5 * (W @ F)


def signal_from_spectrum(F, freqs):
    r"""Continuous signal reconstructed from the (rescaled) DFT: :math:`f(t) = \frac12\sum_k F_k e^{2\pi i f_k t}` (real part)."""
    F, freqs = np.asarray(F, dtype=complex), np.asarray(freqs, dtype=float)

    def s(t):
        t = np.asarray(t, dtype=float)
        return np.real(0.5 * np.exp(2j * np.pi * np.multiply.outer(t, freqs)) @ F)
    return s
