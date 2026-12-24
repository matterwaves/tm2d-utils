"""Detection statistics on tm2d results.

Much terminology and math adapted from Zhang et al., IUCrJ 2025 (doi:10.1107/S2052252524011771).

sigma_n(), snr_map(): the empirical noise level of the scores and the 2DTM SNR map, from a compiled tm2d.ResultsPixel.
threshold(): the Gaussian-noise threshold that allows `false_positives` false detections per search,
    erfc(m / sqrt(2)) = 2 false_positives / N_c, i.e. m = sqrt(2) erfcinv(2 false_positives / N_c).
  For the per-pixel SNR or z-score, N_c = (searched pixels) x (searched parameters), the count of correlations
  (the usual choice; it does not discount defocus or symmetry, so for a symmetric template, or correlated
  neighboring orientations, it is conservative). For the per-parameter z of ResultsParam, which is the
  maximum over the pixels of one correlogram, N_c = the searched pixels of one parameter set.
find_peaks(): greedy non-maximum suppression above a threshold within an exclusion radius, on whichever map is passed.
match_particles(): detections matched to reference particles (e.g. RELION's) within a distance.
local_maxima(), two_feature_pvalue(), pvalue_peaks(): the 2DTM p-value.
gev_threshold(): Get empirical threshold by fitting a generalized extreme value distribution to the maxima of tiles
  of a map (the z-score is a studentized maximum over the search, a Gaussian is only approximate for it) and return
  the value exceeded in `false_positives` tiles of the map on average.

local_maxima, p-value functions, and gev_threshold import SciPy when called; SciPy is not a dependency of tm2d-utils.
"""
from __future__ import annotations

import numpy as np


def sigma_n(results) -> np.ndarray:
    """Empirical noise std of the score over all pixels and searched parameters, one value per micrograph, from a
    compiled tm2d.ResultsPixel (weighted by the rotation weights, if any). Positions where the template does not lie
    fully inside the micrograph are left out. With whitened data the noise model gives 1; the targets and the PSD
    estimate move it slightly."""
    valid = np.asarray(results.get_valid_mask(), bool)
    w = float(results.get_total_weight())
    s1 = np.asarray(results.get_sum_cross(), float)[:, valid]
    s2 = np.asarray(results.get_sum2_cross(), float)[:, valid]
    n = w * valid.sum()
    mean = s1.sum(axis=1) / n
    return np.sqrt(np.maximum(s2.sum(axis=1) / n - mean ** 2, 0.0))


def snr_map(results, empirical: bool = False) -> np.ndarray:
    """The 2DTM SNR map of a compiled tm2d.ResultsPixel. Default: the MIP itself, which is the SNR when the data are
    whitened (unit noise variance by construction). empirical=True divides by sigma_n() instead."""
    mip = np.asarray(results.get_mip())
    if not empirical:
        return mip
    return mip / sigma_n(results)[:, None, None]


def threshold(n_correlations: float, false_positives: float = 1.0) -> float:
    """sqrt(2) erfcinv(2 false_positives / n_correlations), in units of the noise std; computed as the standard normal
    quantile of 1 - false_positives / n_correlations."""
    from statistics import NormalDist
    return float(-NormalDist().inv_cdf(float(false_positives) / float(n_correlations)))


def find_peaks(score_map: np.ndarray, threshold: float, exclusion_radius: float = 10.0, border: int = 0):
    """Peaks of a 2D map above threshold, strongest first, no two closer than exclusion_radius [px], none within
    border px of the edge. Returns an (n, 2) int array of (row, col) and the (n,) peak values."""
    m = np.asarray(score_map, float)
    if border > 0:
        m = m.copy()
        m[:border, :] = m[-border:, :] = -np.inf
        m[:, :border] = m[:, -border:] = -np.inf
    cand = np.argwhere(m > threshold)
    if len(cand) == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    vals = m[cand[:, 0], cand[:, 1]]
    order = np.argsort(-vals, kind="stable")
    cand, vals = cand[order], vals[order]
    taken = np.zeros(len(cand), bool)
    keep = []
    r2 = float(exclusion_radius) ** 2
    for i in range(len(cand)):
        if taken[i]:
            continue
        keep.append(i)
        d2 = np.sum((cand - cand[i]) ** 2, axis=1)
        taken |= d2 < r2
    keep = np.array(keep, int)
    return cand[keep], vals[keep]


def match_particles(positions: np.ndarray, reference: np.ndarray, max_distance: float):
    """Match detections to reference particles (for example a RELION refinement's) by position.

    positions (n, 2) and reference (m, 2) in the same units (say (row, col) [px]). Each detection is matched to its
    nearest reference particle if that lies within max_distance; several detections may match the same particle.
    Returns (match (n,) int, the index into reference or -1; distance (n,) to the nearest reference particle, matched
    or not, NaN when reference is empty; found (m,) int, the first detection, in the order given, that matched each
    reference particle, or -1)."""
    p = np.asarray(positions, float).reshape(-1, 2)
    r = np.asarray(reference, float).reshape(-1, 2)
    match = -np.ones(len(p), int)
    distance = np.full(len(p), np.nan)
    found = -np.ones(len(r), int)
    if len(p) == 0 or len(r) == 0:
        return match, distance, found
    d = np.hypot(p[:, None, 0] - r[None, :, 0], p[:, None, 1] - r[None, :, 1])          # (n, m)
    nearest = d.argmin(1)
    distance = d[np.arange(len(p)), nearest]
    ok = distance <= max_distance
    match[ok] = nearest[ok]
    for i in np.flatnonzero(ok):
        if found[nearest[i]] < 0:
            found[nearest[i]] = i
    return match, distance, found


def gev_threshold(score_map: np.ndarray, false_positives: float = 1.0, tile: int = 16, mask: np.ndarray = None,
                  trim_above: float = None):
    """Threshold from a GEV fit to tile maxima of a score map.

    The map (H, W) or (M, H, W) is cut into tile x tile blocks (a partial last row/column of tiles is dropped; with
    a mask only tiles entirely inside it are used). A GEV is fitted to the block maxima, leaving out maxima above
    trim_above (e.g. a provisional Gaussian threshold, to keep the targets out of the fit), and the threshold m
    solves  n_tiles * P_GEV(block max > m) = false_positives. With tiles about the exclusion area of find_peaks
    (16^2 ~ pi 10^2) this counts false peaks rather than clustered false pixels.

    Returns (m, (shape, loc, scale)) in scipy.stats.genextreme's convention (shape c = -xi)."""
    from scipy.stats import genextreme
    v = np.asarray(score_map, float)
    if v.ndim == 2:
        v = v[None]
    M, H, W = v.shape
    ny, nx = H // tile, W // tile
    blocks = v[:, :ny * tile, :nx * tile].reshape(M, ny, tile, nx, tile)
    bmax = blocks.max(axis=(2, 4))
    keep = np.ones_like(bmax, bool)
    if mask is not None:
        mk = np.broadcast_to(np.asarray(mask, bool), v.shape)[:, :ny * tile, :nx * tile].reshape(M, ny, tile, nx, tile)
        keep = mk.all(axis=(2, 4))
    bmax = bmax[keep & np.isfinite(bmax)]
    n_tiles = bmax.size
    if trim_above is not None:
        bmax = bmax[bmax <= trim_above]
    c, loc, scale = genextreme.fit(bmax)
    m = float(genextreme.isf(false_positives / n_tiles, c, loc, scale))
    return m, (float(c), float(loc), float(scale))


def local_maxima(score_map: np.ndarray, radius: float = 10.0, threshold: float = -np.inf, border: int = 0):
    """All local maxima of a 2D map: pixels equal to the maximum of the disc of `radius` [px] around them and above
    threshold, at least `border` px from the edge. Vectorized (scipy maximum_filter), so it can afford threshold 0 on
    a 4096^2 map, as the p-value needs. Unlike find_peaks (greedy suppression), two maxima closer than radius
    cannot both be kept, and a pixel next to a larger value is never kept. Returns (n, 2) (row, col) and values,
    strongest first."""
    from scipy.ndimage import maximum_filter
    m = np.asarray(score_map, float)
    r = int(np.floor(radius))
    # 1) candidates: maxima of the square inscribed in the disc (separable filter, fast; a superset of the answer)
    a = int(np.floor(radius / np.sqrt(2.0)))
    cand = (m == maximum_filter(m, size=2 * a + 1, mode="constant", cval=-np.inf)) & (m > threshold)
    if border > 0:
        cand[:border, :] = cand[-border:, :] = False
        cand[:, :border] = cand[:, -border:] = False
    pos = np.argwhere(cand)
    # 2) exact disc test on the candidates only, vectorized over chunks of them
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (yy**2 + xx**2 <= radius**2).ravel()
    dy, dx = yy.ravel()[disc], xx.ravel()[disc]
    padded = np.pad(m, r, mode="constant", constant_values=-np.inf)
    keep = np.zeros(len(pos), bool)
    for i0 in range(0, len(pos), 65536):
        pc = pos[i0:i0 + 65536] + r
        nb = padded[pc[:, :1] + dy[None], pc[:, 1:] + dx[None]]
        keep[i0:i0 + 65536] = m[pc[:, 0] - r, pc[:, 1] - r] >= nb.max(axis=1)
    pos = pos[keep]
    vals = m[pos[:, 0], pos[:, 1]]
    order = np.argsort(-vals, kind="stable")
    return pos[order], vals[order]


def probit(values: np.ndarray) -> np.ndarray:
    """Rank-based quantile normalization to N(0, 1): Phi^-1((rank - 1/2) / n), ties averaged."""
    from scipy.special import ndtri
    from scipy.stats import rankdata
    v = np.asarray(values, float)
    return ndtri((rankdata(v) - 0.5) / v.size)


def two_feature_pvalue(z: np.ndarray, snr: np.ndarray, return_transformed: bool = False):
    """2DTM p-value for paired features of the same peaks.

    1. Probit-transform z and the SNR independently: x_k = (x_k1, x_k2).
    2. Fit a zero-mean anisotropic Gaussian: covariance S = empirical covariance of the x_k,
       S = U diag(s1^2, s2^2) U^T.
    3. p_k = probability of a sample in the first quadrant that is rarer than x_k. Whitening
       y = diag(1/s1, 1/s2) U^T x maps the density to N(0, I) and the first quadrant to a wedge of opening angle
       gamma (Eq. 33), so p_k = gamma / (2 pi) exp(-|y_k|^2 / 2) (Eq. 34). gamma is computed as the angle between
       the images of the two axes (equivalent to Eq. 33 without arccot's branch).
    Points outside the first quadrant get p = 1. Vectorized. Returns p (and x if asked)."""
    x = np.stack([probit(z), probit(snr)], axis=1)
    S = np.cov(x, rowvar=False, bias=True)
    evals, U = np.linalg.eigh(S)
    A = (U / np.sqrt(evals)).T                       # y = A x = diag(1/s) U^T x
    a1, a2 = A[:, 0], A[:, 1]                        # images of e1, e2
    gamma = np.arctan2(abs(a1[0] * a2[1] - a1[1] * a2[0]), a1 @ a2)
    y = x @ A.T
    p = gamma / (2 * np.pi) * np.exp(-0.5 * np.sum(y**2, axis=1))
    p = np.where((x[:, 0] > 0) & (x[:, 1] > 0), p, 1.0)
    return (p, x) if return_transformed else p


def pvalue_peaks(zscore_map: np.ndarray, snr_map: np.ndarray, radius: float = 10.0, threshold: float = 0.0,
                 border: int = 0):
    """The p-value detection on one micrograph: local maxima of the z-score map (within radius [px], above
    threshold), their z and SNR, and the p-value of each. Returns a dict with positions (n, 2), z, snr, p, and
    -log10 p, sorted by p (most significant first). Detection: p below a cutoff (e.g. Benjamini-Hochberg over the peaks,
    or a fixed -ln p > 8)."""
    pos, zv = local_maxima(zscore_map, radius=radius, threshold=threshold, border=border)
    sv = np.asarray(snr_map, float)[pos[:, 0], pos[:, 1]]
    p = two_feature_pvalue(zv, sv)
    order = np.argsort(p, kind="stable")
    return dict(positions=pos[order], z=zv[order], snr=sv[order], p=p[order], neg_log10_p=-np.log10(p[order]))
