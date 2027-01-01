"""
Automatic group-aware ROM grid detection and gradient-immune adaptive 1/0 bit
classification with per-bit confidence scoring for Rompar.
"""

import cv2 as cv
import numpy as np


def _to_gray(img):
    """
    Convert BGR or grayscale image to 2D uint8 value/luminance array.
    Uses max(B, G, R) so channel-tinted or warm/red-lit microscope scans (e.g. faint red rings
    in dark zones) retain 100% signal strength while neutral greyscale images are unchanged.
    """
    if img.ndim == 3:
        return cv.max(cv.max(img[:, :, 0], img[:, :, 1]), img[:, :, 2])
    return img


def _subpixel_peaks_1d(prof, nms, thresh):
    """Find local maxima of 1D profile ``prof`` with parabolic sub-pixel refinement."""
    L = len(prof)
    peaks = []
    for i in range(max(2, nms // 2), L - max(2, nms // 2)):
        v = prof[i]
        if v > thresh and v == np.max(prof[max(0, i - nms) : min(L, i + nms + 1)]):
            vl, vr = float(prof[i - 1]), float(prof[i + 1])
            denom = vl - 2.0 * float(v) + vr
            delta = 0.5 * (vl - vr) / denom if abs(denom) > 1e-9 else 0.0
            peaks.append(float(i) + float(np.clip(delta, -0.5, 0.5)))
    return np.array(peaks, dtype=np.float64)


def _iqr_mean(vals):
    """Interquartile (25th-75th percentile) trimmed mean for sub-pixel pitch estimation."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.size < 4:
        return float(np.mean(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    mid = arr[(arr >= q25 - 1e-6) & (arr <= q75 + 1e-6)]
    return float(np.mean(mid)) if mid.size > 0 else float(np.mean(arr))


def _chain_slice_shifts(profs, ref_idx, max_step, trim):
    """
    Track cumulative shift of each 1D profile ``profs[i]`` relative to ``profs[ref_idx]``
    by chaining adjacent valid slices within ``[-max_step, +max_step]``.
    Prevents periodic row/column pitch aliasing on large cumulative skews and ignores
    blank padding slices (e.g. unphotographed margins).
    """
    n = len(profs)
    shifts = np.zeros(n, dtype=np.float64)
    valid = np.ones(n, dtype=bool)
    if n <= 1:
        return shifts, valid

    L = len(profs[ref_idx])
    if L - 2 * trim <= 16 or max_step < 1:
        return shifts, valid

    energies = np.array([float(np.percentile(p[trim : L - trim], 92)) for p in profs], dtype=np.float64)
    med_e = float(np.median(energies[energies > 0])) if np.any(energies > 0) else 0.0
    if med_e <= 1e-6:
        return shifts, valid

    valid = energies >= 0.18 * med_e
    if not valid[ref_idx]:
        good = np.flatnonzero(valid)
        if good.size == 0:
            return shifts, np.ones(n, dtype=bool)
        ref_idx = int(good[np.argmin(np.abs(good - ref_idx))])

    last = ref_idx
    for i in range(ref_idx + 1, n):
        if not valid[i]:
            shifts[i] = shifts[last]
            continue
        prev_s = profs[last][trim : L - trim]
        cur_p = profs[i]
        bs = max(
            range(-max_step, max_step + 1),
            key=lambda s: float(np.dot(prev_s, np.roll(cur_p, s)[trim : L - trim])),
        )
        shifts[i] = shifts[last] - float(bs)
        last = i

    last = ref_idx
    for i in range(ref_idx - 1, -1, -1):
        if not valid[i]:
            shifts[i] = shifts[last]
            continue
        prev_s = profs[last][trim : L - trim]
        cur_p = profs[i]
        bs = max(
            range(-max_step, max_step + 1),
            key=lambda s: float(np.dot(prev_s, np.roll(cur_p, s)[trim : L - trim])),
        )
        shifts[i] = shifts[last] - float(bs)
        last = i

    return shifts, valid


def _estimate_pitch_and_radius(img_gray, roi=None):
    """Auto-estimate fundamental column pitch and bit radius from positive high-pass autocorrelation."""
    if roi is not None:
        rx0, ry0, rw, rh = roi
        sub = img_gray[max(0, ry0) : min(img_gray.shape[0], ry0 + rh), max(0, rx0) : min(img_gray.shape[1], rx0 + rw)]
    else:
        sub = img_gray

    H, W = sub.shape[:2]
    if H < 24 or W < 24:
        return 20, 4

    cy0, cy1 = max(0, H // 2 - 700), min(H, H // 2 + 700)
    cx0, cx1 = max(0, W // 2 - 1000), min(W, W // 2 + 1000)
    probe = sub[cy0:cy1, cx0:cx1].astype(np.float32)

    hp = np.maximum(0.0, cv.GaussianBlur(probe, (0, 0), 2.0) - cv.GaussianBlur(probe, (0, 0), 25.0))
    gx = hp.mean(axis=0)
    gx = gx - gx.mean()

    max_lag = min(160, len(gx) // 3)
    if max_lag <= 7:
        return 20, 4

    ac = np.array([float(np.dot(gx[:-L], gx[L:])) for L in range(6, max_lag)])
    gmax = float(np.max(ac))
    if gmax <= 1e-8:
        return 20, 4

    pitch = 6 + int(np.argmax(ac))
    for i in range(2, len(ac) - 2):
        if ac[i] > ac[i - 1] and ac[i] > ac[i + 1] and ac[i] > 0.35 * gmax:
            pitch = 6 + i
            break

    est_radius = max(2, int(round(0.20 * pitch)))
    return pitch, est_radius


def compute_tophat_and_integral(img_gray, radius):
    """
    Compute multi-scale morphological White Top-Hat background-subtracted image and its
    64-bit integral image. Completely removes macro lighting gradients, lens vignetting,
    and die staining without neighbor-bit bleed.

    For pre-flattened / high-contrast black-and-white images (where >=82% of pixels are
    near-black or near-white and the background floor is already near 0), uses the raw
    luminance directly to avoid morphological halo subtraction next to wide white rails.
    """
    img_gray = _to_gray(img_gray)
    H, W = img_gray.shape[:2]

    step = 4 if (H * W > 4_000_000) else 2
    sample = img_gray[::step, ::step]
    if sample.size > 0:
        bw_frac = float(np.mean((sample <= 40) | (sample >= 215)))
        p20 = float(np.percentile(sample, 20))
        if bw_frac >= 0.82 and p20 <= 25.0:
            tophat_integral = cv.integral(img_gray, sdepth=cv.CV_64F)
            return img_gray, tophat_integral

    r = max(2.0, float(radius))
    open_diam = max(15.0, 8.5 * r)

    if min(H, W) >= 2400 and open_diam >= 28.0:
        ds = 4
    elif min(H, W) >= 800 and open_diam >= 14.0:
        ds = 2
    else:
        ds = 1

    small = cv.resize(img_gray, (max(1, W // ds), max(1, H // ds)), interpolation=cv.INTER_AREA) if ds > 1 else img_gray
    k_px = max(5, int(round(open_diam / ds)) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_px, k_px))
    bg_small = cv.morphologyEx(small, cv.MORPH_OPEN, kernel)
    bg_small = cv.GaussianBlur(bg_small, (0, 0), max(1.0, (1.3 * r) / ds))
    bg = cv.resize(bg_small, (W, H), interpolation=cv.INTER_LINEAR) if ds > 1 else bg_small

    tophat = cv.subtract(img_gray, bg)
    tophat_integral = cv.integral(tophat, sdepth=cv.CV_64F)
    return tophat, tophat_integral


def _otsu_1d(vals, return_stats=False):
    """
    Plateau-centered 128-bin 1D Otsu threshold + robust cluster statistics:
    returns ``(thresh, a0, a1, m0, m1)`` (plus ``(eta2, fisher_iqr)`` if ``return_stats=True``):
      - ``thresh`` centers across flat maximum-variance plateaus / empty inter-class valleys.
      - ``m0, m1`` are the medians of class 0 and class 1.
      - ``a0, a1`` are the 75th percentile of class 0 and 25th percentile of class 1.
      - ``eta2`` is scale-invariant Otsu variance explained (between_var / total_var in [0, 1]).
      - ``fisher_iqr`` is scale-invariant mode separation (m1 - m0) / (iqr0 + iqr1).
    """
    if vals.size < 4:
        m = float(np.mean(vals)) if vals.size else 0.0
        base = (m, m, m + 1.0, m, m + 1.0)
        return (*base, 0.0, 0.0) if return_stats else base

    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax - vmin < 1e-4:
        base = (vmin, vmin, vmax + 1.0, vmin, vmax + 1.0)
        return (*base, 0.0, 0.0) if return_stats else base

    hist, edges = np.histogram(vals, bins=128, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist).astype(np.float64)
    total = w0[-1]
    w1 = total - w0

    sum_all = float(np.sum(hist * centers))
    csum = np.cumsum(hist * centers)
    mu0 = csum / np.maximum(w0, 1.0)
    mu1 = (sum_all - csum) / np.maximum(w1, 1.0)

    between = w0[:-1] * w1[:-1] * ((mu0[:-1] - mu1[:-1]) ** 2)
    bmax = float(np.max(between))
    if bmax <= 0.0:
        mid = 0.5 * (vmin + vmax)
        base = (mid, vmin, vmax, vmin, vmax)
        return (*base, 0.0, 0.0) if return_stats else base

    tot_var = float(np.var(vals))
    eta2 = float(np.clip(bmax / max(1e-9, (total * total) * tot_var), 0.0, 1.0)) if tot_var > 1e-9 else 0.0

    ties = np.flatnonzero(between >= bmax * (1.0 - 1e-5))
    thresh = 0.5 * float(centers[int(ties[0])] + centers[int(ties[-1])])

    s0 = vals[vals <= thresh]
    s1 = vals[vals > thresh]
    if s0.size == 0 or s1.size == 0:
        base = (thresh, vmin, vmax, vmin, vmax)
        return (*base, 0.0, 0.0) if return_stats else base

    max_s0 = float(np.max(s0))
    min_s1 = float(np.min(s1))
    if min_s1 > max_s0:
        thresh = 0.5 * (max_s0 + min_s1)

    m0 = float(np.median(s0))
    m1 = float(np.median(s1))
    sep = max(1e-3, m1 - m0)
    thresh = float(np.clip(thresh, m0 + 0.18 * sep, m1 - 0.18 * sep))

    s0 = vals[vals <= thresh]
    s1 = vals[vals > thresh]
    if s0.size >= 2 and s1.size >= 2:
        q25_0, m0, a0 = [float(v) for v in np.percentile(s0, [25, 50, 75])]
        a1, m1, q75_1 = [float(v) for v in np.percentile(s1, [25, 50, 75])]
        iqr_sum = max(0.5, (a0 - q25_0) + (q75_1 - a1))
        fisher_iqr = float((m1 - m0) / iqr_sum)
    else:
        a0, a1 = m0, m1
        fisher_iqr = 0.0

    a0 = min(a0, thresh - 0.15 * max(1.0, thresh - m0))
    a1 = max(a1, thresh + 0.15 * max(1.0, m1 - thresh))
    base = (thresh, a0, a1, m0, m1)
    return (*base, eta2, fisher_iqr) if return_stats else base


def _inpaint_unimodal_blocks(grid_val, valid_mask, fallback_val):
    """
    Propagate local threshold/cluster statistics from verified bimodal blocks into
    unimodal (all-0 or all-1) blocks via iterative Gaussian normalized convolution so
    unimodal blocks inherit their neighborhood's local grey-tone and contrast regime.
    """
    if not np.any(valid_mask):
        return np.full_like(grid_val, fallback_val, dtype=np.float32)
    if np.all(valid_mask):
        return grid_val.copy()

    w = valid_mask.astype(np.float32)
    num = (grid_val * w).astype(np.float32)
    for sig in (1.2, 2.5, 5.0):
        num_b = cv.GaussianBlur(num, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv.BORDER_REPLICATE)
        w_b = cv.GaussianBlur(w, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv.BORDER_REPLICATE)
        fill = np.where(w_b > 1e-4, num_b / np.maximum(w_b, 1e-4), fallback_val)
        num = np.where(valid_mask, grid_val, fill).astype(np.float32)
        w = np.where(valid_mask, 1.0, np.clip(w_b * 3.0, 0.0, 0.9)).astype(np.float32)
        num = num * w
    return np.where(valid_mask, grid_val, fill).astype(np.float32)


def adaptive_classify_bits(
    tophat_integral,
    raw_integral,
    img_h,
    img_w,
    mg_x,
    mg_y,
    radius,
    confidence_thresh=0.30,
    block_bits=20,
):
    """
    Classify every grid intersection (mg_x, mg_y) into 1/0 using local Top-Hat / luminance
    response, scale-invariant bimodal tiled Otsu thresholds (handling variable grey tones
    and non-constant contrast across the scan), spatial neighborhood interpolation for
    unimodal blocks, and asymmetric cluster-anchored confidence scoring.
    """
    Nr, Nc = mg_x.shape
    if Nr == 0 or Nc == 0:
        empty_b = np.zeros((Nr, Nc), dtype=bool)
        empty_f = np.zeros((Nr, Nc), dtype=np.float32)
        return empty_b, empty_f, empty_b.copy(), empty_f.copy()

    r = max(1, int(round(radius)))
    rx = max(min(r, 4), int(round(0.75 * r)))
    ry = max(min(r, 4), int(round(0.70 * r)))

    x0 = np.clip(mg_x - rx, 0, img_w)
    x1 = np.clip(mg_x + rx + 1, 0, img_w)
    y0 = np.clip(mg_y - ry, 0, img_h)
    y1 = np.clip(mg_y + ry + 1, 0, img_h)
    areas = np.maximum(1, (x1 - x0) * (y1 - y0)).astype(np.float64)

    th_sums = (
        tophat_integral[y1, x1]
        - tophat_integral[y0, x1]
        - tophat_integral[y1, x0]
        + tophat_integral[y0, x0]
    )
    scores = (th_sums / areas).astype(np.float32)

    g_thresh, g_a0, g_a1, g_m0, g_m1 = _otsu_1d(scores.ravel())
    g_sep = max(1.0, g_m1 - g_m0)
    min_local_sep = max(2.5, 0.05 * g_sep)

    n_br = max(1, (Nr + block_bits - 1) // block_bits)
    n_bc = max(1, (Nc + block_bits - 1) // block_bits)
    pad_b = max(6, block_bits // 3)

    grid_T = np.full((n_br, n_bc), g_thresh, dtype=np.float32)
    grid_a0 = np.full((n_br, n_bc), g_a0, dtype=np.float32)
    grid_a1 = np.full((n_br, n_bc), g_a1, dtype=np.float32)
    grid_m0 = np.full((n_br, n_bc), g_m0, dtype=np.float32)
    grid_m1 = np.full((n_br, n_bc), g_m1, dtype=np.float32)
    bimodal_mask = np.zeros((n_br, n_bc), dtype=bool)
    block_meds = np.full((n_br, n_bc), float(np.median(scores)), dtype=np.float32)

    for br in range(n_br):
        r0 = max(0, br * block_bits - pad_b)
        r1 = min(Nr, (br + 1) * block_bits + pad_b)
        for bc in range(n_bc):
            c0 = max(0, bc * block_bits - pad_b)
            c1 = min(Nc, (bc + 1) * block_bits + pad_b)
            sub_s = scores[r0:r1, c0:c1].ravel()
            if sub_s.size == 0:
                continue
            block_meds[br, bc] = float(np.median(sub_s))
            if sub_s.size < 16:
                continue
            lt, la0, la1, lm0, lm1, eta2, fisher_iqr = _otsu_1d(sub_s, return_stats=True)
            l_sep = lm1 - lm0
            n0 = int(np.sum(sub_s <= lt))
            n1 = int(sub_s.size - n0)
            min_sup = max(4, int(0.025 * sub_s.size))
            # Scale-invariant bimodality: accepts dark/low-contrast tiles (even when lm1 < g_thresh!)
            # while rejecting flat single-class 0x00 / 0xFF tiles via eta2 + IQR separation.
            if (
                l_sep >= min_local_sep
                and n0 >= min_sup
                and n1 >= min_sup
                and eta2 >= 0.48
                and fisher_iqr >= 1.15
            ):
                grid_T[br, bc] = lt
                grid_a0[br, bc] = la0
                grid_a1[br, bc] = la1
                grid_m0[br, bc] = lm0
                grid_m1[br, bc] = lm1
                bimodal_mask[br, bc] = True

    if np.any(bimodal_mask) and not np.all(bimodal_mask):
        ref_T = _inpaint_unimodal_blocks(grid_T, bimodal_mask, g_thresh)
        ref_a0 = _inpaint_unimodal_blocks(grid_a0, bimodal_mask, g_a0)
        ref_a1 = _inpaint_unimodal_blocks(grid_a1, bimodal_mask, g_a1)
        ref_m0 = _inpaint_unimodal_blocks(grid_m0, bimodal_mask, g_m0)
        ref_m1 = _inpaint_unimodal_blocks(grid_m1, bimodal_mask, g_m1)
        uni = ~bimodal_mask
        ref_sep = np.maximum(1.0, ref_m1 - ref_m0)
        near_0 = np.abs(block_meds - ref_m0) <= np.abs(block_meds - ref_m1)
        shift = np.where(near_0, block_meds - ref_m0, block_meds - ref_m1)
        shift = np.clip(shift, -0.30 * ref_sep, 0.30 * ref_sep)
        grid_T[uni] = ref_T[uni] + 0.35 * shift[uni]
        grid_a0[uni] = np.maximum(0.0, ref_a0[uni] + 0.35 * shift[uni])
        grid_a1[uni] = ref_a1[uni] + 0.35 * shift[uni]
        grid_m0[uni] = np.maximum(0.0, ref_m0[uni] + 0.35 * shift[uni])
        grid_m1[uni] = ref_m1[uni] + 0.35 * shift[uni]

    if n_br > 1 or n_bc > 1:
        grid_T = cv.GaussianBlur(grid_T, (3, 3), 0.75)
        grid_a0 = cv.GaussianBlur(grid_a0, (3, 3), 0.75)
        grid_a1 = cv.GaussianBlur(grid_a1, (3, 3), 0.75)
        grid_m0 = cv.GaussianBlur(grid_m0, (3, 3), 0.75)
        grid_m1 = cv.GaussianBlur(grid_m1, (3, 3), 0.75)
        T_map = cv.resize(grid_T, (Nc, Nr), interpolation=cv.INTER_LINEAR)
        a0_map = cv.resize(grid_a0, (Nc, Nr), interpolation=cv.INTER_LINEAR)
        a1_map = cv.resize(grid_a1, (Nc, Nr), interpolation=cv.INTER_LINEAR)
        m0_map = cv.resize(grid_m0, (Nc, Nr), interpolation=cv.INTER_LINEAR)
        m1_map = cv.resize(grid_m1, (Nc, Nr), interpolation=cv.INTER_LINEAR)
    else:
        T_map = np.full((Nr, Nc), g_thresh, dtype=np.float32)
        a0_map = np.full((Nr, Nc), g_a0, dtype=np.float32)
        a1_map = np.full((Nr, Nc), g_a1, dtype=np.float32)
        m0_map = np.full((Nr, Nc), g_m0, dtype=np.float32)
        m1_map = np.full((Nr, Nc), g_m1, dtype=np.float32)

    bits = scores > T_map

    local_sep = np.maximum(1.0, m1_map - m0_map)
    min_denom = np.maximum(1.5, 0.12 * local_sep)
    denom_0 = np.maximum(min_denom, T_map - a0_map)
    denom_1 = np.maximum(min_denom, a1_map - T_map)
    raw_conf = np.where(bits, (scores - T_map) / denom_1, (T_map - scores) / denom_0)
    sep_quality = np.clip(local_sep / max(3.5, min_local_sep), 0.0, 1.0)
    confidence = (np.clip(raw_conf, 0.0, 1.0) * sep_quality).astype(np.float32)

    oob = (mg_x < rx) | (mg_x >= img_w - rx) | (mg_y < ry) | (mg_y >= img_h - ry)
    confidence[oob] = 0.0

    if raw_integral is not None:
        half_sep = np.maximum(1.0, 0.5 * local_sep)
        missing_via = (m0_map > 12.0) & (scores < (m0_map - 0.65 * half_sep))
        confidence[missing_via] = np.minimum(confidence[missing_via], float(confidence_thresh) * 0.5)

    low_conf_mask = confidence < float(confidence_thresh)
    return bits, confidence, low_conf_mask, scores


def _dp_place_groups_1d(
    tooth_score,
    group_size,
    step_fn,
    tooth_penalty=None,
    span_penalty=None,
    min_gap_factor=0.78,
):
    """
    Optimal 1D Dynamic Programming placement of non-overlapping groups of ``group_size`` lines
    at 0.5-pixel sub-pixel resolution.
    - Within each group starting at ``pos``, all ``group_size`` lines have strictly uniform
      intra-group spacing ``pos + k * step_fn(pos)`` (k = 0 .. group_size - 1).
    - Between consecutive groups, spacing is flexible (>= ``min_gap_factor * step``) so the
      solver automatically jumps across wider/narrower inter-group gaps (ground vias, power
      rails, wordline straps, or back-to-back byte groups).
    """
    L = len(tooth_score)
    G = max(1, int(group_size))
    grid = np.arange(0.0, float(L - 1), 0.5, dtype=np.float64)
    M = len(grid)
    if M < 8:
        return []

    steps = np.maximum(2.0, step_fn(grid))
    max_span = (G - 1) * steps

    pos_part = np.maximum(0.0, tooth_score)
    p90_pos = float(np.percentile(pos_part, 90))
    if p90_pos <= 1e-6:
        return []

    # Subtract positive baseline floor so flat dark moats/margins have negative tooth score
    # and groups never hang a tooth into an empty moat outside the array
    adj_tooth = tooth_score - 0.16 * p90_pos

    def interp1(arr, pos):
        p = np.clip(pos, 0.0, float(len(arr) - 1.001))
        i0 = p.astype(np.int32)
        f = p - i0
        return (1.0 - f) * arr[i0] + f * arr[i0 + 1]

    valid_start = (grid >= 1.0) & (grid + max_span <= float(L - 2))

    teeth_sum = np.zeros(M, dtype=np.float64)
    pen_teeth_sum = np.zeros(M, dtype=np.float64)
    pen_span_sum = np.zeros(M, dtype=np.float64)

    for k in range(G):
        tk = grid + k * steps
        teeth_sum += interp1(adj_tooth, tk)
        if tooth_penalty is not None:
            pen_teeth_sum += interp1(tooth_penalty, tk)

    if G >= 2:
        mid_tooth_sum = np.zeros(M, dtype=np.float64)
        for k in range(G - 1):
            mk = grid + (k + 0.5) * steps
            mid_tooth_sum += interp1(tooth_score, mk)
            if span_penalty is not None:
                pen_span_sum += interp1(span_penalty, mk)
        mid_term = -0.28 * (mid_tooth_sum / (G - 1))
        pen_avg = (pen_teeth_sum / G) + (pen_span_sum / (G - 1))
    else:
        mid_term = 0.0
        pen_avg = pen_teeth_sum

    raw_group = (teeth_sum / G) + mid_term - pen_avg
    clean_vals = raw_group[valid_start & (pen_avg < 0.25 * p90_pos)]
    if clean_vals.size == 0:
        return []

    p88 = float(np.percentile(clean_vals, 88))
    if p88 <= 1e-6:
        return []

    cost_thresh = 0.18 * p88
    reward = np.where(valid_start, raw_group - cost_thresh, -1e12)

    dp = np.zeros(M + 1, dtype=np.float64)
    take = np.zeros(M, dtype=bool)
    prev_idx = np.full(M, -1, dtype=np.int32)
    min_stride = np.maximum(2, np.round(((G - 1.0 + min_gap_factor) * steps) * 2.0).astype(np.int32))

    for i in range(M):
        skip_v = dp[i]
        r_i = reward[i]
        if r_i > 0.0:
            p_i = i - int(min_stride[i])
            take_v = r_i + (dp[p_i + 1] if p_i >= 0 else 0.0)
            if take_v > skip_v:
                dp[i + 1] = take_v
                take[i] = True
                prev_idx[i] = p_i
                continue
        dp[i + 1] = skip_v

    groups = []
    cur = M - 1
    while cur >= 0:
        if take[cur]:
            groups.append((float(grid[cur]), float(steps[cur])))
            cur = int(prev_idx[cur])
        else:
            cur -= 1
    groups.reverse()
    return groups


def auto_detect_rom_grid(
    img_bgr,
    roi=None,
    hint_radius=0,
    filter_rails=True,
    group_cols=1,
    group_rows=1,
):
    """
    Automatically detect skewed/keystone-tilted horizontal and vertical GridLines across
    ``img_bgr`` (or within ``roi = (x, y, w, h)``), using ``group_cols`` and ``group_rows``
    to enforce strictly uniform bit spacing within each group while auto-detecting each
    group's starting offset across non-uniform inter-group gaps (ground vias, power rails,
    wordline bars, and macro-block boundaries).

    Returns:
        dict with keys:
            'v_lines': list of (start_x_at_y0, end_x_at_yH),
            'h_lines': list of (start_y_at_x0, end_y_at_xW),
            'recommended_radius': int,
            'pitch_x': float,
            'pitch_y': float,
            'col_groups': int,
            'row_groups': int,
    """
    img_gray = _to_gray(img_bgr)
    full_H, full_W = img_gray.shape[:2]

    if roi is not None:
        rx0, ry0, rw, rh = [int(round(v)) for v in roi]
        rx0 = max(0, min(full_W - 16, rx0))
        ry0 = max(0, min(full_H - 16, ry0))
        rx1 = max(rx0 + 16, min(full_W, rx0 + rw))
        ry1 = max(ry0 + 16, min(full_H, ry0 + rh))
        sub = img_gray[ry0:ry1, rx0:rx1]
    else:
        rx0, ry0, rx1, ry1 = 0, 0, full_W, full_H
        sub = img_gray

    H, W = sub.shape[:2]
    G_c = max(1, int(group_cols or 1))
    G_r = max(1, int(group_rows or 1))

    _, auto_r = _estimate_pitch_and_radius(sub)
    est_r = float(hint_radius) if (hint_radius and hint_radius >= 2) else float(auto_r)

    tophat, tophat_integ = compute_tophat_and_integral(sub, est_r)

    sig_fast = max(1.0, 0.34 * est_r)
    sig_slow_y = max(3.2, 1.10 * est_r)
    sig_slow_x = max(2.6, 0.85 * est_r)
    sig_orth = max(1.8, 0.60 * est_r)

    # -------------------------------------------------------------------------
    # 1. Detect horizontal row groups (G_r rows/group) across vertical slices
    # -------------------------------------------------------------------------
    n_xs = min(12, max(2, W // 500)) if W >= 320 else 1
    margin_x = min(250, W // 16) if W >= 400 else 0
    sw = min(1200, max(64, (W - 2 * margin_x) // max(1, n_xs)))
    xs_s = np.linspace(margin_x, max(margin_x, W - margin_x - sw), n_xs, dtype=int)

    y_profs, y_hmod_profs = [], []
    k_horiz_open = max(7, int(round(7.5 * est_r)) | 1)
    kern_horiz = cv.getStructuringElement(cv.MORPH_RECT, (k_horiz_open, 1))
    k_bh = max(5, int(round(1.45 * est_r)) | 1)
    kern_bh = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k_bh, k_bh))

    raw_clean_slices, raw_vh_slices, vh_ratios = [], [], []
    for sx in xs_s:
        sl_u8 = tophat[:, sx : sx + sw]
        # 1D horizontal morphological opening strips continuous horizontal metal/wordline rails
        clean_u8 = cv.subtract(sl_u8, cv.morphologyEx(sl_u8, cv.MORPH_OPEN, kern_horiz))
        sl_clean = clean_u8.astype(np.float32)
        sl = sl_u8.astype(np.float32)
        h_mod = np.abs(
            cv.GaussianBlur(sl, (0, 0), sigmaX=sig_fast, sigmaY=sig_fast)
            - cv.GaussianBlur(sl, (0, 0), sigmaX=max(3.5, 1.35 * est_r), sigmaY=sig_fast)
        )
        y_hmod_profs.append(cv.GaussianBlur(h_mod.mean(axis=1).reshape(-1, 1), (1, 0), max(1.0, 0.25 * est_r)).ravel())
        raw_clean_slices.append(sl_clean)

        if est_r >= 5.0:
            p90_c = float(np.percentile(clean_u8, 90))
            if p90_c > 8.0:
                closed_u8 = cv.morphologyEx(clean_u8, cv.MORPH_CLOSE, kern_bh)
                via_holes = cv.subtract(closed_u8, clean_u8).astype(np.float32) * (
                    closed_u8 > (0.55 * p90_c)
                ).astype(np.float32)
                raw_vh_slices.append(via_holes)
                vh_p95 = float(np.percentile(via_holes.mean(axis=1), 95))
                cl_p95 = max(1.0, float(np.percentile(sl_clean.mean(axis=1), 95)))
                vh_ratios.append(vh_p95 / cl_p95)
            else:
                raw_vh_slices.append(sl_clean)

    # Decide globally across all slices so slice cross-correlation never mixes feature types
    use_via_craters = (est_r >= 5.0) and bool(vh_ratios) and (float(np.median(vh_ratios)) >= 0.045)
    chosen_slices = raw_vh_slices if use_via_craters else raw_clean_slices
    for use_src in chosen_slices:
        dog_y = (
            cv.GaussianBlur(use_src, (0, 0), sigmaX=sig_orth, sigmaY=max(1.0, 0.30 * est_r))
            - cv.GaussianBlur(use_src, (0, 0), sigmaX=sig_slow_y * 1.3, sigmaY=sig_slow_y)
        )
        y_profs.append(cv.GaussianBlur(dog_y.mean(axis=1).reshape(-1, 1), (1, 0), max(0.8, 0.18 * est_r)).ravel())

    ref_idx_y = n_xs // 2
    x_centers = xs_s + sw * 0.5
    x_ref = float(x_centers[ref_idx_y])

    n_yb = min(4, max(1, H // 1800))
    yb_edges = np.linspace(0, H, n_yb + 1, dtype=int)
    max_step_y = max(3, min(18, int(round(1.6 * est_r))))
    band_yc, band_sl_y, band_in_y = [], [], []
    band_shifts = np.zeros((n_yb, n_xs), dtype=np.float64)
    any_valid_x = np.zeros(n_xs, dtype=bool)

    pos_y_profs = [np.maximum(0.0, p) for p in y_profs]
    for yb in range(n_yb):
        by0, by1 = int(yb_edges[yb]), int(yb_edges[yb + 1])
        bh = by1 - by0
        trim_b = min(45, bh // 8)
        sub_profs = [p[by0:by1] for p in pos_y_profs]
        dy_b, val_b = _chain_slice_shifts(sub_profs, ref_idx_y, max_step_y, trim_b)
        any_valid_x |= val_b
        if n_xs >= 2 and int(np.count_nonzero(val_b)) >= 2:
            sl_b, in_b = np.polyfit((x_centers - x_ref)[val_b], dy_b[val_b], 1)
        else:
            sl_b, in_b = 0.0, 0.0
        band_shifts[yb] = np.where(val_b, dy_b, sl_b * (x_centers - x_ref) + in_b)
        band_yc.append(0.5 * (by0 + by1))
        band_sl_y.append(sl_b)
        band_in_y.append(in_b)

    a_sy, b_sy = np.polyfit(band_yc, band_sl_y, 1) if n_yb >= 2 else (0.0, band_sl_y[0])
    a_iy, b_iy = np.polyfit(band_yc, band_in_y, 1) if n_yb >= 2 else (0.0, band_in_y[0])

    y_grid = np.arange(H, dtype=np.float32)
    y_aligned, hmod_aligned = [], []
    for si in range(n_xs):
        if n_xs >= 2 and not any_valid_x[si]:
            continue
        if n_xs >= 2:
            dy_of_y = (
                np.interp(y_grid, band_yc, band_shifts[:, si]).astype(np.float32)
                if n_yb >= 2
                else np.full(H, float(band_shifts[0, si]), dtype=np.float32)
            )
            sy = np.clip(y_grid + dy_of_y, 0.0, float(H - 1))
            i0 = sy.astype(np.int32)
            i1 = np.minimum(i0 + 1, H - 1)
            fr = sy - i0
            y_aligned.append((1.0 - fr) * y_profs[si][i0] + fr * y_profs[si][i1])
            hmod_aligned.append((1.0 - fr) * y_hmod_profs[si][i0] + fr * y_hmod_profs[si][i1])
        else:
            y_aligned.append(y_profs[si])
            hmod_aligned.append(y_hmod_profs[si])
    if not y_aligned:
        y_aligned = y_profs
        hmod_aligned = y_hmod_profs

    mid_dy_meas = band_shifts[n_yb // 2] if n_yb >= 1 else np.zeros(n_xs)
    slope_y_mid = float(a_sy * (0.5 * H) + b_sy)
    int_y_mid = float(a_iy * (0.5 * H) + b_iy)
    val_poly = any_valid_x if int(np.count_nonzero(any_valid_x)) >= 4 else np.ones(n_xs, dtype=bool)
    poly2_y = (
        np.polyfit((x_centers - x_ref)[val_poly], mid_dy_meas[val_poly], 2)
        if int(np.count_nonzero(val_poly)) >= 4
        else np.array([0.0, slope_y_mid, int_y_mid])
    )

    # Normalize each valid vertical slice by its own local p92 amplitude so dim/low-contrast
    # scan regions contribute equally without amplifying empty noise margins
    slice_amps = [float(np.percentile(np.maximum(0.0, ya), 92)) for ya in y_aligned]
    med_y_amp = float(np.median([a for a in slice_amps if a > 0.5])) if any(a > 0.5 for a in slice_amps) else 1.0
    if med_y_amp > 1e-3 and len(y_aligned) >= 2:
        y_normed = []
        hm_normed = []
        for ya, hma, amp in zip(y_aligned, hmod_aligned, slice_amps):
            sc = float(np.clip(med_y_amp / max(0.18 * med_y_amp, amp), 0.5, 4.0))
            y_normed.append(ya * sc)
            hm_normed.append(hma * sc)
        mean_y_signed = np.mean(y_normed, axis=0).astype(np.float64)
        mean_hmod_y = np.mean(hm_normed, axis=0).astype(np.float64)
    else:
        mean_y_signed = np.mean(y_aligned, axis=0).astype(np.float64)
        mean_hmod_y = np.mean(hmod_aligned, axis=0).astype(np.float64)
    mean_y_pos = np.maximum(0.0, mean_y_signed)

    yp_z = mean_y_pos - mean_y_pos.mean()
    min_ly = max(5, int(round(1.8 * est_r)))
    max_ly = min(220, H // 3)
    if max_ly > min_ly + 4:
        ac_y = np.array([float(np.dot(yp_z[:-L], yp_z[L:])) for L in range(min_ly, max_ly)])
        gmax_y = float(np.max(ac_y))
        fund_y = min_ly + int(np.argmax(ac_y))
        for i in range(2, len(ac_y) - 2):
            if ac_y[i] > ac_y[i - 1] and ac_y[i] > ac_y[i + 1] and ac_y[i] > 0.22 * gmax_y:
                fund_y = min_ly + i
                break
    else:
        fund_y = max(8, int(round(4.5 * est_r)))

    nms_y = max(3, int(round(max(1.65 * est_r, 0.20 * fund_y if fund_y > 9.0 * est_r else 0.35 * fund_y))))
    th_y = max(0.5, 0.24 * float(np.percentile(mean_y_pos, 90)))
    raw_y = _subpixel_peaks_1d(mean_y_pos, nms_y, th_y)

    dy_all = np.diff(raw_y) if len(raw_y) >= 4 else np.array([float(fund_y)])
    med_dy = float(np.median(dy_all))

    span_pen_y = np.zeros(H, dtype=np.float64)
    tooth_pen_y = np.zeros(H, dtype=np.float64)
    p90_y = max(1.0, float(np.percentile(mean_y_pos, 90)))

    # Penalize genuinely unphotographed wide top/bottom black padding margins (smoothed over several bit pitches
    # so dark inter-row spaces between sparse thin-ring vias are never penalized)
    row_p995 = np.percentile(sub[:, :: max(1, W // 256)], 99.5, axis=1).astype(np.float32)
    k_pad_y = max(15, int(round(8.0 * est_r)) | 1)
    row_env = cv.GaussianBlur(row_p995.reshape(-1, 1), (1, k_pad_y), 0).ravel()
    tooth_pen_y[row_env < 8.0] = 5.0 * p90_y

    trench_thresh = None
    if G_r == 2 and len(raw_y) >= 8:
        interior_dy = dy_all[2:-2] if dy_all.size >= 8 else dy_all
        q25_dy, q75_dy = np.percentile(interior_dy, [25, 75])
        all_d, all_m = [], []
        for k in range(2, len(raw_y) - 3):
            d = float(raw_y[k + 1] - raw_y[k])
            if 0.72 * q25_dy <= d <= 1.35 * q75_dy:
                all_d.append(d)
                all_m.append(float(mean_hmod_y[int(round(0.5 * (raw_y[k] + raw_y[k + 1])))]))
        all_d = np.array(all_d, dtype=np.float64)
        all_m = np.array(all_m, dtype=np.float64)
        if all_d.size >= 6:
            med_m = float(np.median(all_m))
            hi_mask = all_m >= med_m
            lo_mask = ~hi_mask
            if np.any(hi_mask) and np.any(lo_mask):
                hi_med = float(np.median(all_m[hi_mask]))
                lo_med = float(np.median(all_m[lo_mask]))
                if hi_med > 1.20 * max(0.1, lo_med):
                    step_y_val = _iqr_mean(all_d[hi_mask])
                    hm_z = mean_hmod_y - mean_hmod_y.mean()
                    p_lo = max(6, int(round(1.55 * step_y_val)))
                    p_hi = min(H // 3, int(round(3.80 * step_y_val)))
                    if p_hi > p_lo + 4:
                        ac_hm = np.array([float(np.dot(hm_z[:-L], hm_z[L:])) for L in range(p_lo, p_hi)])
                        ac_max = float(np.max(ac_hm))
                        p_grp_y = float(p_lo + int(np.argmax(ac_hm)))
                        for idx_p in range(2, len(ac_hm) - 2):
                            if ac_hm[idx_p] > ac_hm[idx_p - 1] and ac_hm[idx_p] > ac_hm[idx_p + 1] and ac_hm[idx_p] > 0.35 * ac_max:
                                p_grp_y = float(p_lo + idx_p)
                                break
                        gap_y_val = max(step_y_val * 0.65, p_grp_y - step_y_val)
                    else:
                        gap_y_val = _iqr_mean(all_d[lo_mask])
                    trench_thresh = lo_med + 0.12 * (hi_med - lo_med)
                    is_rail_trench = mean_hmod_y < trench_thresh
                    span_pen_y[is_rail_trench] = 4.0 * p90_y
                    tooth_pen_y[is_rail_trench] = np.maximum(tooth_pen_y[is_rail_trench], 4.0 * p90_y)
                else:
                    step_y_val = _iqr_mean(all_d)
                    gap_y_val = step_y_val
            else:
                step_y_val = med_dy
                gap_y_val = med_dy
        else:
            step_y_val = med_dy
            gap_y_val = med_dy
    else:
        valid_dy = dy_all[(dy_all >= 0.75 * med_dy) & (dy_all <= 1.25 * med_dy)]
        step_y_val = _iqr_mean(valid_dy) if valid_dy.size > 0 else med_dy
        gap_y_val = step_y_val

    min_legit_dy = min(step_y_val, gap_y_val)
    if filter_rails and len(raw_y) >= 10:
        # Top edge select-transistor header (only check very first pair of peaks near y=0)
        if raw_y[0] < 1.1 * min_legit_dy and (raw_y[1] - raw_y[0]) < 0.70 * min_legit_dy:
            y_cut_top = int(round(raw_y[1] + 0.25 * min_legit_dy))
            tooth_pen_y[: max(0, y_cut_top)] = 3.5 * p90_y
        # Bottom edge stacked select-transistor vias (< 0.72 * min_legit_dy)
        K_b = min(5, len(raw_y))
        bd = np.diff(raw_y[-K_b:])
        bad_b = np.flatnonzero(bd < 0.72 * min_legit_dy)
        if bad_b.size > 0:
            j = int(bad_b[0])
            y_cut_bot = int(round(0.5 * (raw_y[-K_b + j] + raw_y[-K_b + j + 1])))
            tooth_pen_y[min(H, y_cut_bot) :] = 3.5 * p90_y

    min_gap_y_fac = max(0.76, 0.82 * (gap_y_val / max(1.0, step_y_val)))
    row_groups = _dp_place_groups_1d(
        mean_y_signed,
        G_r,
        lambda g: np.full_like(g, step_y_val),
        tooth_penalty=tooth_pen_y,
        span_penalty=span_pen_y,
        min_gap_factor=min_gap_y_fac,
    )

    # If the bottommost (or topmost) row group jumped off the regular inter-group lattice into a
    # peripheral select-transistor comb (> 1.24 * median inter-group gap), block that outlier zone
    # and re-solve so the edge group snaps onto the true outer ROM data row pair!
    if filter_rails and len(row_groups) >= 8 and G_r >= 2:
        rg_gaps = np.array(
            [row_groups[m + 1][0] - (row_groups[m][0] + (G_r - 1) * row_groups[m][1]) for m in range(len(row_groups) - 1)],
            dtype=np.float64,
        )
        med_rg_gap = float(np.median(rg_gaps))
        need_resolve = False
        if rg_gaps[-1] > 1.10 * med_rg_gap:
            max_valid_bot = int(round(row_groups[-2][0] + (G_r - 1) * row_groups[-2][1] + 1.08 * med_rg_gap + (G_r - 1) * step_y_val + 4))
            if max_valid_bot < H:
                tooth_pen_y[max_valid_bot:] = 3.5 * p90_y
                need_resolve = True
        if rg_gaps[0] > 1.10 * med_rg_gap and row_groups[0][0] < 1.5 * med_rg_gap:
            min_valid_top = int(round(row_groups[1][0] - 1.08 * med_rg_gap - (G_r - 1) * step_y_val - 4))
            if min_valid_top > 0:
                tooth_pen_y[:min_valid_top] = 3.5 * p90_y
                need_resolve = True
        if need_resolve:
            row_groups = _dp_place_groups_1d(
                mean_y_signed,
                G_r,
                lambda g: np.full_like(g, step_y_val),
                tooth_penalty=tooth_pen_y,
                span_penalty=span_pen_y,
                min_gap_factor=min_gap_y_fac,
            )

    if not row_groups and G_r > 1:
        row_groups = _dp_place_groups_1d(mean_y_signed, 1, lambda g: np.full_like(g, step_y_val), tooth_penalty=tooth_pen_y)
        G_r_eff = 1
    else:
        G_r_eff = G_r

    pre_unpaired_y = []
    if filter_rails and G_r_eff == 2 and len(row_groups) > 4:
        while len(row_groups) > 4:
            y0_g, sy_g = row_groups[0]
            y1_g = y0_g + sy_g
            i0_g, i1_g = int(round(y0_g)), int(round(y1_g))
            s0 = float(np.max(mean_y_pos[max(0, i0_g - 3) : min(H, i0_g + 4)])) if 0 <= i0_g < H else 0.0
            s1 = float(np.max(mean_y_pos[max(0, i1_g - 3) : min(H, i1_g + 4)])) if 0 <= i1_g < H else 0.0
            if s1 < 0.18 * p90_y:
                # Top guide row paired downward into an empty border bar -> discard entire guide pair
                row_groups.pop(0)
            elif s0 < 0.18 * p90_y and s1 >= 0.35 * p90_y:
                # Unpaired top half-group data row (WL_0) paired upward into empty guide bar -> keep only WL_0!
                row_groups.pop(0)
                pre_unpaired_y = [float(y1_g)]
                break
            else:
                break

    final_y = pre_unpaired_y + [yg + r * sy_g for yg, sy_g in row_groups for r in range(G_r_eff)]

    # Shared-drain NOR ROMs with paired rows (G_r == 2, gap_y > 1.25 * step_y) often start at the
    # top boundary with a single unpaired half-group row (WL_0) if not already extracted above.
    if (
        not pre_unpaired_y
        and filter_rails
        and G_r_eff == 2
        and len(row_groups) >= 8
        and trench_thresh is not None
        and gap_y_val > 1.25 * step_y_val
        and len(raw_y) >= 4
    ):
        y_first = float(row_groups[0][0])
        y_expect_wl0 = y_first - gap_y_val
        if y_expect_wl0 >= 1.5 * est_r:
            near_idx = np.flatnonzero(np.abs(raw_y - y_expect_wl0) <= 0.18 * gap_y_val)
            if near_idx.size > 0:
                best_k = int(near_idx[np.argmax([mean_y_pos[int(round(raw_y[k]))] for k in near_idx])])
                y_wl0 = float(raw_y[best_k])
                mid_below = int(round(0.5 * (y_wl0 + y_first)))
                # Require strong via peak, horizontal separator rail between WL_0 and Pair 1,
                # AND no 42px upper partner (confirming it is an unpaired half-group, not a guide!)
                has_rail_below = (0 <= mid_below < H) and (mean_hmod_y[mid_below] < trench_thresh)
                y_partner_up = int(round(y_wl0 - step_y_val))
                no_upper_partner = (y_partner_up < 0) or (mean_y_pos[y_partner_up] < 0.25 * p90_y)
                if mean_y_pos[int(round(y_wl0))] >= 0.40 * p90_y and has_rail_below and no_upper_partner:
                    final_y.insert(0, y_wl0)

    sub_h_lines = [
        (
            float(ym + (a_iy * ym + b_iy) + (a_sy * ym + b_sy) * (0.0 - x_ref)),
            float(ym + (a_iy * ym + b_iy) + (a_sy * ym + b_sy) * (float(W) - x_ref)),
        )
        for ym in final_y
    ]

    # -------------------------------------------------------------------------
    # 2. Detect vertical column groups (G_c cols/group) with keystone slope_x(x)
    # -------------------------------------------------------------------------
    n_ys = min(8, max(2, H // 350)) if H >= 320 else 1
    margin_y = min(160, H // 16) if H >= 400 else 0
    sh = min(600, max(64, (H - 2 * margin_y) // max(1, n_ys)))
    ys_s = np.linspace(margin_y, max(margin_y, H - margin_y - sh), n_ys, dtype=int)
    y_centers = ys_s + sh * 0.5
    y_ref = float(y_centers[n_ys // 2])

    n_xb = min(8, max(1, W // 2500))
    xb_edges = np.linspace(0, W, n_xb + 1, dtype=int)
    zone_xc, zone_sl, zone_int = [], [], []
    full_x_dog_signed = np.zeros(W, dtype=np.float64)

    zone_raw_profs = []
    zone_amps = []
    for zb in range(n_xb):
        zx0, zx1 = int(xb_edges[zb]), int(xb_edges[zb + 1])
        zw = zx1 - zx0
        z_profs_signed = []
        for sy in ys_s:
            sl = tophat[sy : sy + sh, zx0:zx1].astype(np.float32)
            dog = (
                cv.GaussianBlur(sl, (0, 0), sigmaX=sig_fast * 1.05, sigmaY=sig_orth)
                - cv.GaussianBlur(sl, (0, 0), sigmaX=sig_slow_x, sigmaY=sig_slow_y * 1.3)
            )
            z_profs_signed.append(dog.mean(axis=0))

        smooth_pos = [
            cv.GaussianBlur(np.maximum(0.0, p).reshape(1, -1), (0, 1), max(0.8, 0.18 * est_r)).ravel()
            for p in z_profs_signed
        ]
        trim_z = min(30, zw // 10)
        max_step_x = max(3, min(16, int(round(1.5 * est_r))))
        dx_m, val_z = _chain_slice_shifts(smooth_pos, n_ys // 2, max_step_x, trim_z)
        zone_valid = int(np.count_nonzero(val_z)) >= 2 and float(np.median([np.percentile(p, 92) for p in smooth_pos])) > 0.5
        if n_ys >= 2 and int(np.count_nonzero(val_z)) >= 2:
            sl_z, int_z = np.polyfit((y_centers - y_ref)[val_z], dx_m[val_z], 1)
        else:
            sl_z, int_z = 0.0, 0.0
        if zone_valid or n_xb == 1:
            zone_xc.append(0.5 * (zx0 + zx1))
            zone_sl.append(sl_z)
            zone_int.append(int_z)
        z_acc = np.zeros(zw, dtype=np.float64)
        valid_slices_z = [idx_s for idx_s in range(n_ys) if val_z[idx_s]] if np.any(val_z) else list(range(n_ys))
        for idx_s in valid_slices_z:
            z_acc += np.roll(z_profs_signed[idx_s], -int(round(dx_m[idx_s]))) / max(1, len(valid_slices_z))
        z_amp = float(np.percentile(np.maximum(0.0, z_acc), 92))
        zone_raw_profs.append((zx0, zx1, z_acc))
        zone_amps.append(z_amp)

    # Local-gain normalize horizontal zones so faint/low-contrast sides of a scan have equal column peak height
    pos_amps = [a for a in zone_amps if a > 0.5]
    med_z_amp = float(np.median(pos_amps)) if pos_amps else 1.0
    for (zx0, zx1, z_acc), z_amp in zip(zone_raw_profs, zone_amps):
        if med_z_amp > 1e-3 and n_xb >= 2 and z_amp > 0.04 * med_z_amp:
            sc_z = float(np.clip(med_z_amp / max(0.12 * med_z_amp, z_amp), 0.5, 5.5))
        else:
            sc_z = 1.0
        full_x_dog_signed[zx0:zx1] = z_acc * sc_z

    if len(zone_xc) >= 2:
        a_sx, b_sx = np.polyfit(zone_xc, zone_sl, 1)
        a_ix, b_ix = np.polyfit(zone_xc, zone_int, 1)
    elif len(zone_xc) == 1:
        a_sx, b_sx = 0.0, zone_sl[0]
        a_ix, b_ix = 0.0, zone_int[0]
    else:
        a_sx, b_sx, a_ix, b_ix = 0.0, 0.0, 0.0, 0.0

    full_x_dog_signed = (
        cv.GaussianBlur(full_x_dog_signed.reshape(1, -1).astype(np.float32), (0, 1), max(0.8, 0.16 * est_r))
        .ravel()
        .astype(np.float64)
    )
    full_x_pos = np.maximum(0.0, full_x_dog_signed)

    min_lx = max(5, int(round(1.8 * est_r)))
    max_lx = min(160, W // 4)
    if max_lx > min_lx + 4:
        xp_z = full_x_pos - full_x_pos.mean()
        ac_x = np.array([float(np.dot(xp_z[:-L], xp_z[L:])) for L in range(min_lx, max_lx)])
        gmax_x = float(np.max(ac_x))
        fund_x = min_lx + int(np.argmax(ac_x))
        for i in range(2, len(ac_x) - 2):
            if ac_x[i] > ac_x[i - 1] and ac_x[i] > ac_x[i + 1] and ac_x[i] > 0.32 * gmax_x:
                fund_x = min_lx + i
                break
    else:
        fund_x = max(8, int(round(4.5 * est_r)))

    nms_x = max(3, int(round(0.36 * fund_x)))
    th_x = max(0.5, 0.20 * float(np.percentile(full_x_pos, 90)))
    cands_arr = _subpixel_peaks_1d(full_x_pos, nms_x, th_x)
    cands = cands_arr.tolist()

    # Fit smooth local intra-group step_x(x) from sub-pixel intra-group neighbor spacings
    if len(cands_arr) >= 4:
        dx_raw = np.diff(cands_arr)
        dx_pos = 0.5 * (cands_arr[:-1] + cands_arr[1:])
        intra_mask = (dx_raw >= 0.84 * fund_x) & (dx_raw <= 1.16 * fund_x)
        med_sx = _iqr_mean(dx_raw[intra_mask]) if np.any(intra_mask) else float(fund_x)
        if int(np.count_nonzero(intra_mask)) >= 12 and W >= 4000:
            sx_slope, sx_inter = np.polyfit(dx_pos[intra_mask], dx_raw[intra_mask], 1)
            step_x_fn = lambda gx: sx_slope * gx + sx_inter
        else:
            step_x_fn = lambda gx: np.full_like(gx, med_sx, dtype=np.float64)
    else:
        med_sx = float(fund_x)
        step_x_fn = lambda gx: np.full_like(gx, med_sx, dtype=np.float64)

    # -------------------------------------------------------------------------
    # 3. Identify non-data columns (power rails, O-vias, peripheral margins)
    # -------------------------------------------------------------------------
    tooth_pen_x = np.zeros(W, dtype=np.float64)
    span_pen_x = np.zeros(W, dtype=np.float64)
    p90_x = max(1.0, float(np.percentile(full_x_pos, 90)))

    # Penalize genuinely unphotographed wide left/right black padding margins
    col_p995 = np.percentile(sub[:: max(1, H // 256), :], 99.5, axis=0).astype(np.float32)
    k_pad_x = max(15, int(round(8.0 * est_r)) | 1)
    col_env = cv.GaussianBlur(col_p995.reshape(1, -1), (k_pad_x, 1), 0).ravel()
    tooth_pen_x[col_env < 8.0] = 5.0 * p90_x

    if filter_rails and len(cands) >= 6 and len(final_y) >= 5:
        rx_b = max(1, int(round(0.14 * fund_x)))
        ry_b = max(1, int(round(0.18 * fund_x)))
        fy_arr = np.array(final_y, dtype=np.float64)
        scores = np.zeros((len(final_y), len(cands)), dtype=np.float32)
        off_scores = np.zeros((max(1, len(final_y) - 1), len(cands)), dtype=np.float32)

        local_sl = a_sx * cands_arr + b_sx
        local_in = a_ix * cands_arr + b_ix
        dx_from_ref = cands_arr - x_ref
        curv_term = poly2_y[0] * (dx_from_ref ** 2) - poly2_y[0] * float(np.mean((x_centers - x_ref) ** 2))

        for ri, ym in enumerate(final_y):
            yc_f = ym + (a_iy * ym + b_iy) + (a_sy * ym + b_sy) * dx_from_ref + curv_term
            xc = np.round(cands_arr + local_in + local_sl * (yc_f - y_ref)).astype(np.int32)
            yc = np.round(yc_f).astype(np.int32)
            x0, x1 = np.clip(xc - rx_b, 0, W), np.clip(xc + rx_b + 1, 0, W)
            y0, y1 = np.clip(yc - ry_b, 0, H), np.clip(yc + ry_b + 1, 0, H)
            scores[ri] = (
                tophat_integ[y1, x1] - tophat_integ[y0, x1] - tophat_integ[y1, x0] + tophat_integ[y0, x0]
            ) / np.maximum(1, (x1 - x0) * (y1 - y0))

            if ri + 1 < len(final_y):
                ym_mid = 0.5 * (ym + final_y[ri + 1])
                yc_mf = ym_mid + (a_iy * ym_mid + b_iy) + (a_sy * ym_mid + b_sy) * dx_from_ref + curv_term
                xc_m = np.round(cands_arr + local_in + local_sl * (yc_mf - y_ref)).astype(np.int32)
                yc_m = np.round(yc_mf).astype(np.int32)
                xm0, xm1 = np.clip(xc_m - rx_b, 0, W), np.clip(xc_m + rx_b + 1, 0, W)
                ry_m = max(1, ry_b // 2)
                ym0, ym1 = np.clip(yc_m - ry_m, 0, H), np.clip(yc_m + ry_m + 1, 0, H)
                off_scores[ri] = (
                    tophat_integ[ym1, xm1] - tophat_integ[ym0, xm1] - tophat_integ[ym1, xm0] + tophat_integ[ym0, xm0]
                ) / np.maximum(1, (xm1 - xm0) * (ym1 - ym0))

        row_dy = np.diff(fy_arr)
        med_rdy = 0.5 * (float(np.percentile(row_dy, 25)) + float(np.percentile(row_dy, 75)))
        has_paired_rows = (np.std(row_dy) > 0.03 * med_rdy) and (len(final_y) >= 8)
        if has_paired_rows:
            wide_mask = row_dy > med_rdy
            narrow_mask = ~wide_mask
            off_strap = off_scores[wide_mask].mean(axis=0) if np.any(wide_mask) else off_scores.mean(axis=0)
            off_chan = off_scores[narrow_mask].mean(axis=0) if np.any(narrow_mask) else off_scores.mean(axis=0)
            if np.median(off_chan) > np.median(off_strap):
                off_strap, off_chan = off_chan, off_strap
        else:
            off_strap = off_scores.mean(axis=0)
            off_chan = off_scores.mean(axis=0)

        k_rows = min(15, max(3, (len(final_y) // 2) | 1))
        scores_hp = scores - cv.blur(scores, (1, k_rows))
        c_stds = scores_hp.std(axis=0)
        c_means = scores.mean(axis=0)
        med_chan = float(np.median(off_chan))
        med_strap = float(np.median(off_strap))
        distinct_chan = med_strap > 1.25 * med_chan

        # Use sliding local 17-column medians so dim/low-contrast scan zones compare rails/O-vias
        # against their own local contrast regime rather than distant bright columns
        win_c = 8
        n_cands = len(cands)
        bad_col = np.zeros(n_cands, dtype=bool)
        is_rail = np.zeros(n_cands, dtype=bool)
        for i in range(n_cands):
            lo_i, hi_i = max(0, i - win_c), min(n_cands, i + win_c + 1)
            loc_med_std = max(1e-3, float(np.median(c_stds[lo_i:hi_i])))
            loc_med_mean = max(1e-3, float(np.median(c_means[lo_i:hi_i])))
            loc_med_chan = max(1e-3, float(np.median(off_chan[lo_i:hi_i])))

            hi_on = max(float(c_means[i]), float(off_strap[i]))
            lo_on = min(float(c_means[i]), float(off_strap[i]))
            # 1. Continuous vertical power rail: stays bright straight across dark inter-group horizontal channels
            if distinct_chan and off_chan[i] > max(1.55 * loc_med_chan, 0.70 * c_means[i]) and c_means[i] > 0.50 * loc_med_mean:
                bad_col[i] = True
                is_rail[i] = True
            elif c_stds[i] < 0.52 * loc_med_std and off_chan[i] > max(1.45 * loc_med_chan, 0.65 * c_means[i]) and c_means[i] > 0.55 * loc_med_mean:
                bad_col[i] = True
                is_rail[i] = True
            # 2. Isolated O-ground via column (paired-strap ROMs): zero bit modulation, bright rings, dark inter-pair channel & dark notch
            elif (
                has_paired_rows
                and distinct_chan
                and c_stds[i] < 0.55 * loc_med_std
                and hi_on > 0.60 * loc_med_mean
                and (lo_on < 0.62 * hi_on or off_chan[i] < 0.48 * max(med_chan, loc_med_chan))
            ):
                bad_col[i] = True
            # 3. Unpaired ROM constant bright ground/select bar between column groups
            elif (not has_paired_rows or not distinct_chan) and c_stds[i] < 0.48 * loc_med_std and c_means[i] > 0.78 * loc_med_mean:
                bad_col[i] = True

        pen_hw = max(2, int(round(0.30 * fund_x)))
        for i in np.flatnonzero(bad_col):
            cx = int(cands[i])
            x0, x1 = max(0, cx - pen_hw), min(W, cx + pen_hw + 1)
            tooth_pen_x[x0:x1] = 4.0 * p90_x
            span_pen_x[x0:x1] = 4.0 * p90_x

        for i in range(len(cands) - 1):
            gap_cx = cands[i + 1] - cands[i]
            # Skip integer 2x pitch gaps (~1.88..2.14 * fund_x) when neither neighbor is bad_col,
            # so a single faint/missed column peak inside a dim scan zone never blocks its group!
            is_single_missed_col = (
                (not bad_col[i])
                and (not bad_col[i + 1])
                and (1.88 * fund_x <= gap_cx <= 2.14 * fund_x)
            )
            if gap_cx > 1.45 * fund_x and not is_single_missed_col:
                x0 = int(round(cands[i] + 0.35 * fund_x))
                x1 = int(round(cands[i + 1] - 0.35 * fund_x))
                if x1 > x0:
                    tooth_pen_x[max(0, x0) : min(W, x1)] = 3.0 * p90_x
                    span_pen_x[max(0, x0) : min(W, x1)] = 4.0 * p90_x

        kept_c = np.flatnonzero(~bad_col).tolist()
        rail_xs = cands_arr[is_rail]
        if len(kept_c) > 20:
            clusters, cur = [], [kept_c[0]]
            for ki in kept_c[1:]:
                xp, xc_cur = cands[cur[-1]], cands[ki]
                has_r = bool(np.any((rail_xs > xp) & (rail_xs < xc_cur)))
                is_moat = (ki == cur[-1] + 1) and ((xc_cur - xp) > 1.68 * fund_x) and not (1.88 * fund_x <= (xc_cur - xp) <= 2.14 * fund_x)
                # Note: an excluded O-via between two valid groups produces (xc_cur - xp) ~ 3.5*fund_x,
                # so only prune genuinely tiny (< min(4, G_c)) peripheral stub clusters!
                if has_r or is_moat or (xc_cur - xp) > 2.35 * fund_x:
                    clusters.append(cur)
                    cur = [ki]
                else:
                    cur.append(ki)
            clusters.append(cur)
            max_cl = max(len(cl) for cl in clusters)
            min_cl_need = min(max(2, G_c // 2), max(2, int(0.15 * max_cl)))
            for cl in clusters:
                if len(cl) < min_cl_need:
                    x0 = max(0, int(cands[cl[0]] - 0.4 * fund_x))
                    x1 = min(W, int(cands[cl[-1]] + 0.4 * fund_x) + 1)
                    tooth_pen_x[x0:x1] = 4.0 * p90_x

    col_groups = _dp_place_groups_1d(
        full_x_dog_signed,
        G_c,
        step_x_fn,
        tooth_penalty=tooth_pen_x,
        span_penalty=span_pen_x,
        min_gap_factor=0.82,
    )
    if not col_groups and G_c > 1:
        col_groups = _dp_place_groups_1d(full_x_dog_signed, 1, step_x_fn, tooth_penalty=tooth_pen_x)
        G_c_eff = 1
    else:
        G_c_eff = G_c

    final_x = [xg + k * sx_g for xg, sx_g in col_groups for k in range(G_c_eff)]

    # -------------------------------------------------------------------------
    # 4. Extrapolate detected ROI lines into full-image GridLine(start, end)
    # -------------------------------------------------------------------------
    full_h_lines = []
    for ys_i, ye_i in sub_h_lines:
        sl = (ye_i - ys_i) / max(1.0, float(W))
        y_at_0 = float(ry0) + ys_i + sl * (0.0 - float(rx0))
        y_at_W = float(ry0) + ys_i + sl * (float(full_W) - float(rx0))
        full_h_lines.append((y_at_0, y_at_W))

    full_v_lines = []
    for xm in final_x:
        sl_loc = a_sx * float(xm) + b_sx
        in_loc = a_ix * float(xm) + b_ix
        x_at_0 = float(rx0) + float(xm) + in_loc + sl_loc * ((0.0 - float(ry0)) - y_ref)
        x_at_H = float(rx0) + float(xm) + in_loc + sl_loc * ((float(full_H) - float(ry0)) - y_ref)
        full_v_lines.append((x_at_0, x_at_H))

    rec_radius = max(2, int(round(0.20 * min(med_sx, max(0.75 * med_sx, step_y_val)))))
    return {
        "v_lines": full_v_lines,
        "h_lines": full_h_lines,
        "recommended_radius": rec_radius,
        "pitch_x": float(med_sx),
        "pitch_y": float(step_y_val),
        "col_groups": len(col_groups),
        "row_groups": len(row_groups),
    }
