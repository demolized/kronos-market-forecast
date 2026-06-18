"""Surface-roughness analysis for price series.

Treats log-price as a measured surface profile (ISO 4287 / ISO 21920 spirit):
a Gaussian profile filter (ISO 16610-21) splits the profile into a smooth
*waviness* component (trend) and a *roughness* residual (texture), and the
standard amplitude/spacing/shape parameters are computed on those components.

All profile values are log-price multiplied by 100, so every amplitude
parameter reads directly in percent: Ra = 0.35 means the price wiggles an
average of 0.35% around its local trend. The cutoff wavelength lambda_c is
expressed in bars.
"""
from dataclasses import dataclass

import numpy as np

# ISO 16610-21 Gaussian weighting constant: 50% transmission at lambda_c.
_ALPHA = float(np.sqrt(np.log(2.0) / np.pi))


def gaussian_filter(profile: np.ndarray, cutoff: int) -> np.ndarray:
    """Return the waviness (low-pass mean line) of a profile.

    Implements the ISO 16610-21 Gaussian profile filter by direct
    convolution, with reflected ends (the standard's end-effect zone is
    handled by reflection rather than truncation).
    """
    z = np.asarray(profile, dtype=np.float64)
    if cutoff < 2 or len(z) < 4:
        return z.copy()
    half = int(cutoff)  # kernel support +/- lambda_c (weight ~1e-7 at the edge)
    x = np.arange(-half, half + 1, dtype=np.float64)
    s = np.exp(-np.pi * (x / (_ALPHA * cutoff)) ** 2)
    s /= s.sum()
    padded = np.pad(z, half, mode="reflect")
    return np.convolve(padded, s, mode="valid")


@dataclass
class RoughnessParams:
    ra: float    # arithmetic mean deviation of roughness profile (%)
    rq: float    # RMS deviation (%)
    rz: float    # mean peak-to-valley over sampling lengths (%)
    rsm: float   # mean spacing of profile elements (bars)
    rsk: float   # skewness of roughness profile (dimensionless)
    rku: float   # kurtosis of roughness profile (dimensionless, Pearson)
    wa: float    # arithmetic mean deviation of form-removed waviness (%)

    def as_dict(self) -> dict:
        return {k: float(v) for k, v in self.__dict__.items()}


def _rsm(r: np.ndarray, rq: float) -> float:
    """Mean spacing between profile elements: distance between successive
    upward mean-line crossings, with a +/-10%-of-Rq hysteresis band so
    micro-wiggles do not register as elements (ISO height discrimination)."""
    if rq <= 0:
        return float("nan")
    band = 0.1 * rq
    crossings = []
    armed = r[0] < -band
    for i in range(1, len(r)):
        if r[i] < -band:
            armed = True
        elif armed and r[i] > band:
            crossings.append(i)
            armed = False
    if len(crossings) < 2:
        return float(len(r))  # fewer than two elements: spacing ~ window size
    return float(np.mean(np.diff(crossings)))


def _rz(r: np.ndarray, cutoff: int) -> float:
    """Mean peak-to-valley height over consecutive sampling lengths of
    lambda_c bars (ISO evaluates five; we use as many whole ones as fit)."""
    n_seg = max(1, len(r) // cutoff)
    heights = []
    for k in range(n_seg):
        seg = r[k * cutoff:(k + 1) * cutoff]
        if len(seg) >= 2:
            heights.append(seg.max() - seg.min())
    return float(np.mean(heights)) if heights else float("nan")


def roughness_params(close: np.ndarray, cutoff: int) -> RoughnessParams:
    """Compute the parameter set for a close-price window at one cutoff."""
    z = 100.0 * np.log(np.asarray(close, dtype=np.float64))  # percent units
    w = gaussian_filter(z, cutoff)
    r = z - w

    ra = float(np.mean(np.abs(r)))
    rq = float(np.sqrt(np.mean(r ** 2)))
    if rq > 0:
        rsk = float(np.mean(r ** 3) / rq ** 3)
        rku = float(np.mean(r ** 4) / rq ** 4)
    else:
        rsk, rku = 0.0, 0.0

    # Waviness amplitude after form removal (least-squares line = "form")
    x = np.arange(len(w), dtype=np.float64)
    coef = np.polyfit(x, w, 1)
    wa = float(np.mean(np.abs(w - np.polyval(coef, x))))

    return RoughnessParams(
        ra=ra, rq=rq, rz=_rz(r, cutoff), rsm=_rsm(r, rq),
        rsk=rsk, rku=rku, wa=wa,
    )


def fingerprint(close: np.ndarray, cutoffs: list) -> dict:
    """Multi-scale texture fingerprint: parameters across cutoff wavelengths."""
    return {c: roughness_params(close, c).as_dict() for c in cutoffs}


# ---------------------------------------------------------------------------
# Texture-match scoring (forecast realism)
# ---------------------------------------------------------------------------
# Parameters compared via |log ratio| (scale-free); skewness via |difference|
# because its sign legitimately straddles zero.
_LOG_RATIO_KEYS = ("ra", "rq", "rz", "rsm", "rku", "wa")
_DIFF_KEYS = ("rsk",)


def texture_error(pred: dict, real: dict) -> float:
    """Mean texture mismatch between two parameter dicts (lower is better)."""
    errs = []
    for k in _LOG_RATIO_KEYS:
        p, r = pred.get(k), real.get(k)
        if p and r and p > 0 and r > 0 and np.isfinite(p) and np.isfinite(r):
            errs.append(abs(np.log(p / r)))
    for k in _DIFF_KEYS:
        p, r = pred.get(k), real.get(k)
        if p is not None and r is not None and np.isfinite(p) and np.isfinite(r):
            errs.append(abs(p - r))
    return float(np.mean(errs)) if errs else float("nan")


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Self-test on synthetic profiles with known properties.
    # ------------------------------------------------------------------
    rng = np.random.default_rng(7)
    n = 4000

    # 1) Pure sine "price": period 32 bars, log-amplitude 1% -> after a
    #    cutoff well above the period, roughness keeps the sine:
    #    Ra = 2A/pi, Rq = A/sqrt(2), Rz ~ 2A, RSm = period, Rku = 1.5.
    A = 1.0  # percent
    t = np.arange(n)
    sine_price = np.exp(A / 100.0 * np.sin(2 * np.pi * t / 32))
    p = roughness_params(sine_price, cutoff=128)
    print("sine:    Ra=%.3f (exp %.3f)  Rq=%.3f (exp %.3f)  Rz=%.3f (exp ~%.1f)  "
          "RSm=%.1f (exp 32)  Rku=%.2f (exp 1.50)"
          % (p.ra, 2 * A / np.pi, p.rq, A / np.sqrt(2), p.rz, 2 * A, p.rsm, p.rku))
    assert abs(p.ra - 2 * A / np.pi) < 0.02
    assert abs(p.rq - A / np.sqrt(2)) < 0.02
    assert abs(p.rsm - 32) < 1.0
    assert abs(p.rku - 1.5) < 0.05

    # 2) Gaussian white noise on log-price, sigma=0.5%: Rq ~ sigma (part of
    #    the variance moves into waviness, so slightly below), Rku ~ 3.
    sigma = 0.5
    noise_price = np.exp(sigma / 100.0 * rng.standard_normal(n))
    p = roughness_params(noise_price, cutoff=64)
    print("noise:   Rq=%.3f (exp ~%.2f)  Rku=%.2f (exp ~3)  Rsk=%.2f (exp ~0)"
          % (p.rq, sigma, p.rku, p.rsk))
    assert abs(p.rq - sigma) < 0.05
    assert abs(p.rku - 3.0) < 0.3
    assert abs(p.rsk) < 0.2

    # 3) Sine + trend: waviness should absorb the trend; form removal makes
    #    Wa reflect only long undulations, and a long-period sine (256 bars)
    #    lands in waviness at cutoff 64 (transmission to roughness ~0).
    slow = np.exp(0.05 * t / n + 2.0 / 100.0 * np.sin(2 * np.pi * t / 256))
    p = roughness_params(slow, cutoff=64)
    print("slow:    Ra=%.4f (exp ~0)  Wa=%.3f (exp ~%.3f)"
          % (p.ra, p.wa, 2 * 2.0 / np.pi))
    assert p.ra < 0.1
    assert abs(p.wa - 2 * 2.0 / np.pi) < 0.15

    # 4) texture_error: identical dicts -> 0; doubled Ra -> ln2 contribution.
    d = p.as_dict()
    assert texture_error(d, d) == 0.0
    d2 = dict(d, ra=d["ra"] * 2)
    assert texture_error(d2, d) > 0
    print("texture_error self-test OK")
    print("ALL SELF-TESTS PASSED")
