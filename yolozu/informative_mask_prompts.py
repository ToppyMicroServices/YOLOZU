"""Experimental, model-independent informative prompts for box-to-mask refinement.

Inspired by PinPoint (Sadeghi et al., arXiv:2605.26689). This is a bounded
CPU adaptation, not a reproduction of the published implementation or a
qualified inference route. No model loading, network access or file I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Callable, Sequence

import numpy as np

Box = tuple[int, int, int, int]
Point = tuple[int, int]
MAX_CROP_PIXELS = 1_048_576


@dataclass(frozen=True)
class PointLabel:
    index: int
    label: int  # 1 = target, 0 = not target
    confidence: float


@dataclass(frozen=True)
class MaskResult:
    status: str
    reason: str | None
    candidates: tuple[Point, ...]
    retained: tuple[Point, ...]
    labels: tuple[int, ...]
    mask: np.ndarray | None


def _validate(image: np.ndarray, box: Box) -> None:
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or image.dtype != np.uint8):
        raise ValueError("image must be HxWx3 uint8 RGB")
    if len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("box must contain four integer pixel coordinates")
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("box must be nonempty, in bounds and half-open")


def _mean(a: np.ndarray, r: int) -> np.ndarray:
    """Square neighborhood mean using a summed-area table."""
    pad = [(r, r), (r, r)] + [(0, 0)] * (a.ndim - 2)
    z = np.pad(a, pad, mode="edge")
    integ = np.pad(z, [(1, 0), (1, 0)] + [(0, 0)] * (a.ndim - 2))
    integ = integ.cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    k = 2 * r + 1
    return (integ[k:, k:] - integ[:-k, k:] - integ[k:, :-k]
            + integ[:-k, :-k]) / (k * k)


def _norm(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [5, 95])
    if hi - lo <= 1e-8:
        return np.zeros_like(a, dtype=float)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def _lab(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(float) / 255
    lin = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
    xyz = lin @ np.array([[.4124564, .2126729, .0193339],
                         [.3575761, .7151522, .1191920],
                         [.1804375, .0721750, .9503041]])
    xyz /= np.array([.95047, 1., 1.08883])
    d = 6 / 29
    f = np.where(xyz > d**3, np.cbrt(xyz), xyz / (3*d*d) + 4/29)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack((116*y - 16, 500*(x-y), 200*(y-z)), axis=-1)


def _gradient(rgb: np.ndarray) -> np.ndarray:
    gray = rgb.astype(float) @ np.array([.299, .587, .114])
    # Separable binomial smoothing approximates a 1-pixel Gaussian.
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (2, 2)
        a = np.moveaxis(np.pad(gray, pad, mode="edge"), axis, 0)
        n = gray.shape[axis]
        gray = np.moveaxis(sum(k*a[i:i+n] for i, k in
                               enumerate((1, 4, 6, 4, 1))) / 16, 0, axis)
    p = np.pad(gray, 1, mode="edge")
    gx = (p[:-2, 2:] + 2*p[1:-1, 2:] + p[2:, 2:]
          - p[:-2, :-2] - 2*p[1:-1, :-2] - p[2:, :-2])
    gy = (p[2:, :-2] + 2*p[2:, 1:-1] + p[2:, 2:]
          - p[:-2, :-2] - 2*p[:-2, 1:-1] - p[:-2, 2:])
    return np.hypot(gx, gy)


def select_points(image: np.ndarray, box: Box, *, budget: int = 5,
                  fusion: str = "mult") -> tuple[Point, ...]:
    """Return unlabeled full-image (x,y) candidates; never assume foreground.

    Square instead of disk neighborhoods and 16 instead of 256 entropy bins
    bound the CPU implementation. Tiny/flat boxes can return no candidates.
    """
    _validate(image, box)
    if type(budget) is not int or not 1 <= budget <= 32:
        raise ValueError("budget must be an integer in [1,32]")
    if fusion not in ("mult", "msm"):
        raise ValueError("fusion must be mult or msm")
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    if min(w, h) < 3:
        return ()
    ih, iw = image.shape[:2]
    left, top = max(0, x0-int(.2*w)), max(0, y0-int(.2*h))
    right, bottom = min(iw, x1+int(.2*w)), min(ih, y1+int(.2*h))
    if (right-left)*(bottom-top) > MAX_CROP_PIXELS:
        raise ValueError("extended crop exceeds CPU pixel budget")
    crop = image[top:bottom, left:right]
    diag = hypot(w, h)
    r = min(32, max(1, round(.03*diag)))
    outer = min(64, max(r+1, round(.09*diag)))
    lab = _lab(crop)
    inner_mean = _mean(lab, r)
    ni, no = (2*r+1)**2, (2*outer+1)**2
    ring_mean = (_mean(lab, outer)*no-inner_mean*ni)/(no-ni)
    saliency = _norm(np.linalg.norm(inner_mean-ring_mean, axis=2))
    gradient = _gradient(crop)
    edges = _norm(_mean(gradient, min(32, max(1, round(.025*diag)))))
    bins = np.minimum(15, (_norm(gradient)*16).astype(np.int32))
    entropy = np.zeros_like(gradient)
    for level in range(16):
        prob = np.clip(_mean(bins == level, r), 0, 1)
        entropy -= prob*np.log(np.maximum(prob, 1e-12))
    entropy = _norm(entropy)
    yy, xx = np.ogrid[top:bottom, left:right]
    prior = _norm(np.exp(-((xx-(x0+x1-1)/2)**2
                          +(yy-(y0+y1-1)/2)**2)/(2*(.25*diag)**2)))
    if fusion == "mult":
        score = saliency*(1-edges)*(1-entropy)*prior
    else:
        score = saliency*np.maximum(1-.5*edges-1.5*entropy, 0)*prior
    # Find 3x3 maxima before excluding the box boundary.
    p = np.pad(score, 1, constant_values=-np.inf)
    maxima = np.ones(score.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            maxima &= score >= p[dy:dy+score.shape[0], dx:dx+score.shape[1]]
    interior = np.zeros_like(maxima)
    interior[y0-top+1:y1-top-1, x0-left+1:x1-left-1] = True
    ys, xs = np.where(maxima & interior & (score > .001))
    base = score[ys, xs]
    nearest = np.full(base.shape, np.inf)
    chosen: list[Point] = []
    for _ in range(budget):
        if not len(base):
            break
        values = base*(-np.expm1(-nearest/(2*(.1*diag)**2)))
        i = int(np.argmax(values))
        if values[i] <= .001:
            break
        chosen.append((int(xs[i])+left, int(ys[i])+top))
        nearest = np.minimum(nearest, (xs-xs[i])**2+(ys-ys[i])**2)
    return tuple(chosen)


Verifier = Callable[[np.ndarray, str, Box, tuple[Point, ...]], Sequence[PointLabel]]
Segmenter = Callable[[np.ndarray, Box, tuple[Point, ...], tuple[int, ...]], np.ndarray]


def refine_mask(image: np.ndarray, box: Box, query: str, *,
                verifier: Verifier, segmenter: Segmenter,
                budget: int = 5, fusion: str = "mult",
                threshold: float = .7) -> MaskResult:
    """Select, verify and segment once; uncertainty is not a negative mask.

    The supplied verifier must label candidate indices explicitly. Its confidence
    is a filter, not a calibrated probability. Callback errors propagate.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be nonempty")
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    candidates = select_points(image, box, budget=budget, fusion=fusion)
    if not candidates:
        return MaskResult("abstain", "no_candidates", (), (), (), None)
    responses = tuple(verifier(image, query, box, candidates))
    by_index: dict[int, PointLabel] = {}
    for item in responses:
        if (not isinstance(item, PointLabel) or type(item.index) is not int
                or not 0 <= item.index < len(candidates)
                or item.index in by_index or type(item.label) is not int
                or item.label not in (0, 1) or not isfinite(item.confidence)
                or not 0 <= item.confidence <= 1):
            raise ValueError("invalid verifier response")
        by_index[item.index] = item
    if len(by_index) != len(candidates):
        raise ValueError("verifier must label every candidate exactly once")
    indices = [i for i in range(len(candidates))
               if by_index[i].confidence >= threshold]
    points = tuple(candidates[i] for i in indices)
    labels = tuple(by_index[i].label for i in indices)
    if 1 not in labels:
        return MaskResult("abstain", "no_verified_positive", candidates,
                          points, labels, None)
    mask = np.asarray(segmenter(image, box, points, labels))
    if mask.shape != image.shape[:2] or mask.dtype != np.bool_:
        raise ValueError("segmenter must return a full-image boolean mask")
    if not mask.any() or any(bool(mask[y, x]) != bool(label)
                             for (x, y), label in zip(points, labels)):
        return MaskResult("abstain", "inconsistent_mask", candidates,
                          points, labels, None)
    return MaskResult("generated", None, candidates, points, labels, mask.copy())


def sam2_segmenter(predictor: object) -> Segmenter:
    """Adapt an explicitly loaded SAM2ImagePredictor; no downloads or imports."""
    def run(image: np.ndarray, box: Box, points: tuple[Point, ...],
            labels: tuple[int, ...]) -> np.ndarray:
        predictor.set_image(image)
        masks, _, _ = predictor.predict(
            box=np.asarray(box, dtype=np.float32),
            point_coords=np.asarray(points, dtype=np.float32).reshape(-1, 2) if points else None,
            point_labels=np.asarray(labels, dtype=np.int32) if points else None,
            multimask_output=False,
        )
        masks = np.asarray(masks)
        if masks.shape != (1, *image.shape[:2]) or masks.dtype != np.bool_:
            raise ValueError("expected a single boolean SAM2 mask")
        return masks[0]
    return run
