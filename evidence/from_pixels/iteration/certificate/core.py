"""Calibrate state constraints for a frozen linear score correction.

Input state v subtracts v @ B from all class logits. Calibration examples are
iid from the declared source population and independent of B and the shape.
"""
from dataclasses import dataclass
import numpy as np
from math import log, log1p


def order_index(n, eps, delta):
    """One-based lower tolerance rank. Zero requests a frozen classifier."""
    if n <= 0 or not (0 < eps < 1 and 0 < delta < 1):
        raise ValueError("Need positive sample size and probabilities in (0,1)")
    log_pmf = n * log1p(-eps)
    log_cdf = -np.inf
    for j in range(n):
        log_cdf = np.logaddexp(log_cdf, log_pmf)
        if log_cdf > log(delta):
            return j
        log_pmf += log(n-j) - log(j+1) + log(eps) - log1p(-eps)
    return n


def support_matrix(B, geometry, low, high):
    """Support in all pairwise score-difference directions, in [winner, rival] order."""
    n_classes = B.shape[1]
    output = np.zeros((n_classes, n_classes), dtype=np.float64)
    # Processing one coordinate at a time also works for a 1000-way head.
    for axis, b in enumerate(B):
        direction = b[:, None] - b[None, :]
        if geometry == "ball":
            output += direction * direction
        else:
            output += np.maximum(low[axis] * direction, high[axis] * direction)
    return np.sqrt(output) if geometry == "ball" else output


def first_flip(logits, support):
    logits = np.asarray(logits)
    out = np.full(len(logits), np.inf)
    for start in range(0, len(logits), 512):
        part = logits[start:start + 512].astype(np.float64)
        winners = part.argmax(1)
        gap = part[np.arange(len(part)), winners, None] - part
        direction = support[winners]
        ratios = np.full_like(gap, np.inf)
        np.divide(gap, direction, out=ratios, where=direction > 0)
        out[start:start+len(part)] = ratios.min(1)
    return out


@dataclass
class Limit:
    shape: str
    radius: float
    rank: int
    quant: int
    support: np.ndarray
    lo_int: np.ndarray
    hi_int: np.ndarray

    def critical(self, logits):
        return first_flip(logits, self.support)

    def envelope(self, logits):
        if self.radius == 0:
            return np.zeros(len(logits), dtype=bool)
        # Weak inequality counts any tie as an error, irrespective of the tie-breaker.
        crit = self.critical(logits)
        return np.isfinite(crit) & (crit <= self.radius)

    def clip(self, q):
        q = np.asarray(q, dtype=np.int64)
        if self.shape == "ball":
            length = np.linalg.norm(q)
            bound = self.radius * self.quant
            if length > bound:
                q = np.trunc(q * (bound / length)).astype(np.int64)
        return np.clip(q, self.lo_int, self.hi_int)


def fit_bounds(B, calibration_logits, shift_means, eps=.05, delta=.05, quant=4096):
    """Build independently prespecified certified box/ball and empirical box control."""
    B, means = np.asarray(B, dtype=np.float64), np.asarray(shift_means, dtype=np.float64)
    calibration_logits = np.asarray(calibration_logits)
    if means.ndim != 2 or B.ndim != 2 or means.shape[1] != B.shape[0]:
        raise ValueError("Expected shift means [perturbations,rank] and B [rank,classes]")
    if calibration_logits.ndim != 2 or calibration_logits.shape[1] != B.shape[1]:
        raise ValueError("Incompatible calibration logits and class-score map")
    if not np.isfinite(B).all() or not np.isfinite(means).all() or not np.isfinite(calibration_logits).all():
        raise ValueError("State fitting requires finite input arrays")
    low = np.minimum(0., means.min(axis=0))
    high = np.maximum(0., means.max(axis=0))
    full_low = np.full(len(low), -32768, dtype=np.int64)
    full_high = np.full(len(high), 32767, dtype=np.int64)
    n = len(calibration_logits)
    k = order_index(n, eps, delta)
    output = {}
    for shape in ("box", "ball"):
        support = support_matrix(B, shape, low, high)
        crit = np.sort(first_flip(calibration_logits, support))
        configs = [(shape, k)]
        if shape == "box":
            configs.append(("empirical_box", max(1, int(np.ceil(n * eps)))))
        for label, idx in configs:
            # An inward safety margin also covers near ties created by floating-point
            # evaluation in a different order, e.g. explicitly enumerating all vertices.
            threshold = crit[idx - 1] if idx else 0.
            if np.isinf(threshold):
                # A finite shape already covers all representable useful states.
                if shape == "ball":
                    radius = np.sqrt(len(low)) * 32768. / quant
                else:
                    widths = np.r_[-low[low < 0.], high[high > 0.]]
                    radius = 32768. / (quant * widths.min()) if widths.size else 0.
            else:
                radius = max(0., float(np.nextafter(threshold * (1.-1e-12), 0.)))
            if shape == "box":
                lo = np.maximum(-32768, np.ceil(np.maximum(-32768., radius*quant*low))).astype(np.int64)
                hi = np.minimum(32767, np.floor(np.minimum(32767., radius*quant*high))).astype(np.int64)
            else:
                lo, hi = full_low, full_high
            output[label] = Limit(shape, radius, idx, quant, support, lo, hi)
    return output

