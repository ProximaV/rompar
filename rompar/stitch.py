#!/usr/bin/env python3
"""
ROM microscope tile stitcher for Rompar.

Assembles a grid of overlapping microscope tiles named ``y-x.<ext>`` (where ``y`` is row
and ``x`` is column) into a single seamlessly aligned image ready for Rompar.

Key capabilities tailored for mask-ROM die imagery:
1. Vignetting-immune high-pass preprocessing + exact full-overlap Zero-mean Normalized
   Cross-Correlation (ZNCC) via cropped-strip FFT and 64-bit integral images.
2. Periodic bit-lattice disambiguation using multi-peak 2x2 quad loop-closure consensus
   so repetitive ROM bit patterns never alias by a column or wordline pitch.
3. Automatic detection and bridging of occasional non-overlapping stage gaps using
   adjacent rows/columns in the 2D tile graph.
4. Two-pass split-half subpixel correspondence refinement and Huber-weighted 2D rigid
   (translation + micro-rotation) Gauss-Newton global alignment, plus optional global
   wordline auto-leveling.
5. Memory-efficient strip-tiled distance-weighted (sharp-center) seam blending.
"""

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import re
import sys
import time

import cv2 as cv
import numpy as np


TILE_PATTERN = re.compile(r"^(\d+)-(\d+)\.(tiff?|png|bmp|jpe?g)$", re.IGNORECASE)


def discover_tiles(input_dir):
    """Discover ``y-x.<ext>`` tile files in ``input_dir``."""
    input_path = pathlib.Path(input_dir)
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")

    tiles = {}
    for entry in sorted(os.listdir(input_path)):
        m = TILE_PATTERN.match(entry)
        if not m:
            continue
        r, c = int(m.group(1)), int(m.group(2))
        tiles[(r, c)] = input_path / entry

    if not tiles:
        raise ValueError(
            f"No tile images matching 'y-x.(tif|tiff|png|bmp|jpg)' found in {input_path}"
        )
    return tiles


def _subpixel_peak_2d(surf, x_vals, y_vals, iy, ix):
    """Parabolic 2D subpixel refinement around integer peak (iy, ix)."""
    ny, nx = surf.shape
    sx = float(x_vals[ix]) if x_vals is not None else float(ix)
    sy = float(y_vals[iy]) if y_vals is not None else float(iy)
    if 0 < ix < nx - 1:
        v0, v1, v2 = float(surf[iy, ix - 1]), float(surf[iy, ix]), float(surf[iy, ix + 1])
        denom = 2.0 * (v0 - 2.0 * v1 + v2)
        if abs(denom) > 1e-7 and v1 >= v0 and v1 >= v2:
            step = ( float(x_vals[1] - x_vals[0]) if x_vals is not None and len(x_vals) > 1 else 1.0 )
            sx += float(np.clip((v0 - v2) / denom, -0.5, 0.5)) * step
    if 0 < iy < ny - 1:
        v0, v1, v2 = float(surf[iy - 1, ix]), float(surf[iy, ix]), float(surf[iy + 1, ix])
        denom = 2.0 * (v0 - 2.0 * v1 + v2)
        if abs(denom) > 1e-7 and v1 >= v0 and v1 >= v2:
            step = ( float(y_vals[1] - y_vals[0]) if y_vals is not None and len(y_vals) > 1 else 1.0 )
            sy += float(np.clip((v0 - v2) / denom, -0.5, 0.5)) * step
    return sx, sy, float(surf[iy, ix])


def _zncc_surface_cropped(subA, subB, dxv, dyv, ox, oy, min_area=900):
    """Compute exact full-overlap ZNCC surface over candidate shifts (dxv, dyv)."""
    hA, wA = subA.shape
    hB, wB = subB.shape
    pH = cv.getOptimalDFTSize(hA + hB)
    pW = cv.getOptimalDFTSize(wA + wB)

    fA = np.fft.rfft2(subA, s=(pH, pW))
    fB = np.fft.rfft2(subB, s=(pH, pW))
    cc = np.fft.irfft2(fA * np.conj(fB), s=(pH, pW))

    iA1 = cv.integral(subA, sdepth=cv.CV_64F)
    iA2 = cv.integral(subA * subA, sdepth=cv.CV_64F)
    iB1 = cv.integral(subB, sdepth=cv.CV_64F)
    iB2 = cv.integral(subB * subB, sdepth=cv.CV_64F)

    LDX, LDY = np.meshgrid(dxv - ox, dyv - oy)
    ax0 = np.maximum(0, LDX)
    ax1 = np.minimum(wA, wB + LDX)
    ay0 = np.maximum(0, LDY)
    ay1 = np.minimum(hA, hB + LDY)

    bx0 = np.maximum(0, -LDX)
    bx1 = np.minimum(wB, wA - LDX)
    by0 = np.maximum(0, -LDY)
    by1 = np.minimum(hB, hA - LDY)

    area = np.maximum(0, ax1 - ax0).astype(np.float64) * np.maximum(0, ay1 - ay0).astype(np.float64)
    safe_area = np.maximum(area, 1.0)

    sA = iA1[ay1, ax1] - iA1[ay0, ax1] - iA1[ay1, ax0] + iA1[ay0, ax0]
    sA2 = iA2[ay1, ax1] - iA2[ay0, ax1] - iA2[ay1, ax0] + iA2[ay0, ax0]
    sB = iB1[by1, bx1] - iB1[by0, bx1] - iB1[by1, bx0] + iB1[by0, bx0]
    sB2 = iB2[by1, bx1] - iB2[by0, bx1] - iB2[by1, bx0] + iB2[by0, bx0]

    cc_sub = cc[LDY % pH, LDX % pW]
    num = cc_sub - (sA * sB) / safe_area
    varA = np.maximum(0.0, sA2 - (sA * sA) / safe_area)
    varB = np.maximum(0.0, sB2 - (sB * sB) / safe_area)
    zncc = (num / (np.sqrt(varA * varB) + 1e-8)).astype(np.float32)
    zncc[area < min_area] = -1.0
    return zncc


def _extract_peaks(zncc, dxv, dyv, k=10, nms_rad=12):
    """Extract top-K distinct local maxima from a 2D ZNCC surface."""
    ksize = 2 * nms_rad + 1
    dil = cv.dilate(zncc, np.ones((ksize, ksize), np.uint8))
    ys, xs = np.nonzero((zncc == dil) & (zncc > 0.10))
    if ys.size == 0:
        iy, ix = divmod(int(np.argmax(zncc)), zncc.shape[1])
        return [_subpixel_peak_2d(zncc, dxv, dyv, iy, ix)]
    order = np.argsort(zncc[ys, xs])[::-1][:k]
    return [_subpixel_peak_2d(zncc, dxv, dyv, int(ys[i]), int(xs[i])) for i in order]


def _estimate_wordline_angle_deg(hp_imgs, sample_keys):
    """
    Estimate dominant horizontal ROM wordline channel angle (in degrees) across sample tiles.
    Blurs horizontally first so staggered bit straps merge into continuous horizontal bands
    and cannot create diagonal bit-harmonic false peaks.
    """
    angles = []
    test_degs = np.linspace(-1.5, 1.5, 151)
    for k in sample_keys:
        im = hp_imgs[k]
        small = cv.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv.INTER_AREA)
        # Merge individual bit dots horizontally while keeping vertical band edges sharp
        banded = cv.GaussianBlur(small, (0, 0), sigmaX=14.0, sigmaY=1.0)
        gy = np.abs(cv.Sobel(banded, cv.CV_32F, 0, 1, ksize=3))
        sh, sw = gy.shape
        center = (sw * 0.5, sh * 0.5)
        pad_y, pad_x = sh // 6, sw // 6
        scores = np.empty(len(test_degs), dtype=np.float64)
        for idx, deg in enumerate(test_degs):
            M = cv.getRotationMatrix2D(center, float(deg), 1.0)
            rot = cv.warpAffine(gy, M, (sw, sh), flags=cv.INTER_LINEAR)
            crop = rot[pad_y : sh - pad_y, pad_x : sw - pad_x]
            scores[idx] = float(np.var(crop.mean(axis=1)))
        best_i = int(np.argmax(scores))
        best_deg = float(test_degs[best_i])
        if 0 < best_i < len(test_degs) - 1:
            v0, v1, v2 = scores[best_i - 1], scores[best_i], scores[best_i + 1]
            d2 = 2.0 * (v0 - 2.0 * v1 + v2)
            if abs(d2) > 1e-9 and v1 >= v0 and v1 >= v2:
                step = float(test_degs[1] - test_degs[0])
                best_deg += float(np.clip((v0 - v2) / d2, -0.5, 0.5)) * step
        angles.append(best_deg)
    return float(np.median(angles)) if angles else 0.0


def _collect_split_half_correspondences(hp_imgs, active_edges, tx, ty, th, log_s, node_idx, W, H, sr=8):
    """
    Extract multi-segment subpixel correspondences along every active seam, centered on the
    current 4-DOF similarity pose (tx, ty, theta, s = exp(log_s)).
    Clips the search region in B rather than shrinking A's overlap by 2*sr so narrow (~30px)
    vertical overlaps are never dropped at larger search radii.
    """
    cw, ch = W * 0.5, H * 0.5
    scales = np.exp(log_s)
    c_th = np.cos(th)
    s_th = np.sin(th)
    corrs = []

    for u, v, kind, mx_init, my_init, msc in active_edges:
        iu, iv = node_idx[u], node_idx[v]
        A_im, B_im = hp_imgs[u], hp_imgs[v]

        # Predict tile v center in tile u's local pixel frame
        dxw_c = tx[iv] - tx[iu]
        dyw_c = ty[iv] - ty[iu]
        inv_su = 1.0 / scales[iu]
        dx_pred = (c_th[iu] * dxw_c + s_th[iu] * dyw_c) * inv_su
        dy_pred = (-s_th[iu] * dxw_c + c_th[iu] * dyw_c) * inv_su
        dx0, dy0 = int(round(dx_pred)), int(round(dy_pred))

        # Inset template in A by a small fixed 4px border margin regardless of sr
        pad_a = 4
        ax0 = max(pad_a, dx0 + pad_a)
        ax1 = min(W - pad_a, W + dx0 - pad_a)
        ay0 = max(pad_a, dy0 + pad_a)
        ay1 = min(H - pad_a, H + dy0 - pad_a)
        ov_w, ov_h = ax1 - ax0, ay1 - ay0
        if ov_w < 10 or ov_h < 10:
            continue

        if kind == "H" and ov_h >= 240:
            t1 = ay0 + ov_h // 3
            t2 = ay0 + (2 * ov_h) // 3
            segments = [(ax0, ax1, ay0, t1 - 6), (ax0, ax1, t1 + 6, t2 - 6), (ax0, ax1, t2 + 6, ay1)]
        elif kind == "V" and ov_w >= 240:
            t1 = ax0 + ov_w // 3
            t2 = ax0 + (2 * ov_w) // 3
            segments = [(ax0, t1 - 6, ay0, ay1), (t1 + 6, t2 - 6, ay0, ay1), (t2 + 6, ax1, ay0, ay1)]
        else:
            segments = [(ax0, ax1, ay0, ay1)]

        inv_sv = 1.0 / scales[iv]
        for tx0, tx1, ty0, ty1 in segments:
            pw, ph = tx1 - tx0, ty1 - ty0
            if pw < 10 or ph < 10:
                continue

            cx_A = 0.5 * (tx0 + tx1)
            cy_A = 0.5 * (ty0 + ty1)

            # Map (cx_A, cy_A) from tile u -> world -> tile v using current similarity pose
            dxa, dya = cx_A - cw, cy_A - ch
            Xw = tx[iu] + scales[iu] * (c_th[iu] * dxa - s_th[iu] * dya)
            Yw = ty[iu] + scales[iu] * (s_th[iu] * dxa + c_th[iu] * dya)
            dxw, dyw = Xw - tx[iv], Yw - ty[iv]
            pred_cx_B = cw + (c_th[iv] * dxw + s_th[iv] * dyw) * inv_sv
            pred_cy_B = ch + (-s_th[iv] * dxw + c_th[iv] * dyw) * inv_sv

            bx0 = int(round(pred_cx_B - 0.5 * pw))
            by0 = int(round(pred_cy_B - 0.5 * ph))
            sx0 = max(0, bx0 - sr)
            sy0 = max(0, by0 - sr)
            sx1 = min(W, bx0 + pw + sr)
            sy1 = min(H, by0 + ph + sr)
            if sx1 - sx0 < pw + 2 or sy1 - sy0 < ph + 2:
                continue

            tpl = A_im[ty0:ty1, tx0:tx1]
            srch = B_im[sy0:sy1, sx0:sx1]
            res = cv.matchTemplate(srch, tpl, cv.TM_CCOEFF_NORMED)
            _, pk_val, _, pk_loc = cv.minMaxLoc(res)
            # Reject peaks pinned directly on the search window border (indicates clipped/out-of-range shift)
            rh, rw = res.shape
            lx, ly = pk_loc[0], pk_loc[1]
            if pk_val < 0.58 or (rw > 4 and (lx == 0 or lx == rw - 1)) or (rh > 4 and (ly == 0 or ly == rh - 1)):
                continue

            sub_lx, sub_ly, _ = _subpixel_peak_2d(res, None, None, ly, lx)
            cx_B = sx0 + sub_lx + 0.5 * pw
            cy_B = sy0 + sub_ly + 0.5 * ph
            corrs.append((u, v, cx_A, cy_A, cx_B, cy_B, float(pk_val ** 2)))

    return corrs


def _solve_similarity_gauss_newton(coords, corrs, active_edges, tx, ty, th, log_s, iterations=6):
    """
    Nonlinear Gauss-Newton + Huber IRLS solver for per-tile 4-DOF similarity poses
    (tx, ty, theta, log_s). Eliminates linear similarity scale-collapse bias completely
    while compensating inter-pass Z-focus magnification differences.
    """
    N = len(coords)
    node_idx = {rc: i for i, rc in enumerate(coords)}

    for it in range(iterations):
        rows_J = []
        rhs_r = []
        scales = np.exp(log_s)
        c_th = np.cos(th)
        s_th = np.sin(th)

        for u, v, dxa, dya, dxb, dyb, w0 in corrs:
            iu, iv = node_idx[u], node_idx[v]
            ru_x = c_th[iu] * dxa - s_th[iu] * dya
            ru_y = s_th[iu] * dxa + c_th[iu] * dya
            rv_x = c_th[iv] * dxb - s_th[iv] * dyb
            rv_y = s_th[iv] * dxb + c_th[iv] * dyb

            Xu = tx[iu] + scales[iu] * ru_x
            Yu = ty[iu] + scales[iu] * ru_y
            Xv = tx[iv] + scales[iv] * rv_x
            Yv = ty[iv] + scales[iv] * rv_y

            rx, ry = Xu - Xv, Yu - Yv
            rmag = math.hypot(rx, ry)
            huber = 1.0 if (it == 0 or rmag <= 1.2) else (1.2 / rmag)
            sw = math.sqrt(max(1e-4, w0 * huber))

            # dX/d(tx, ty, th, log_s) = (1, 0, -s*ru_y, s*ru_x)
            j1 = np.zeros(4 * N, dtype=np.float64)
            j1[4 * iu] = sw
            j1[4 * iu + 2] = sw * (-scales[iu] * ru_y)
            j1[4 * iu + 3] = sw * (scales[iu] * ru_x)
            j1[4 * iv] = -sw
            j1[4 * iv + 2] = -sw * (-scales[iv] * rv_y)
            j1[4 * iv + 3] = -sw * (scales[iv] * rv_x)
            rows_J.append(j1)
            rhs_r.append(-sw * rx)

            # dY/d(tx, ty, th, log_s) = (0, 1, +s*ru_x, s*ru_y)
            j2 = np.zeros(4 * N, dtype=np.float64)
            j2[4 * iu + 1] = sw
            j2[4 * iu + 2] = sw * (scales[iu] * ru_x)
            j2[4 * iu + 3] = sw * (scales[iu] * ru_y)
            j2[4 * iv + 1] = -sw
            j2[4 * iv + 2] = -sw * (scales[iv] * rv_x)
            j2[4 * iv + 3] = -sw * (scales[iv] * rv_y)
            rows_J.append(j2)
            rhs_r.append(-sw * ry)

        # Smoothness within same row (focus stays constant along a row scan) vs light across rows
        for u, v, kind, *_ in active_edges:
            iu, iv = node_idx[u], node_idx[v]
            w_th = 60.0 if kind == "H" else 15.0
            w_sc = 250.0 if kind == "H" else 8.0

            r_th = np.zeros(4 * N, dtype=np.float64)
            r_th[4 * iu + 2] = w_th
            r_th[4 * iv + 2] = -w_th
            rows_J.append(r_th)
            rhs_r.append(-w_th * (th[iu] - th[iv]))

            r_sc = np.zeros(4 * N, dtype=np.float64)
            r_sc[4 * iu + 3] = w_sc
            r_sc[4 * iv + 3] = -w_sc
            rows_J.append(r_sc)
            rhs_r.append(-w_sc * (log_s[iu] - log_s[iv]))

        # Anchor tile 0 pose (tx_0, ty_0, th_0 = 0, log_s_0 = 0)
        for p_off in range(4):
            anc = np.zeros(4 * N, dtype=np.float64)
            anc[p_off] = 200.0
            rows_J.append(anc)
            rhs_r.append(0.0)

        delta, _, _, _ = np.linalg.lstsq(np.vstack(rows_J), np.asarray(rhs_r, dtype=np.float64), rcond=None)
        tx = tx + delta[0::4]
        ty = ty + delta[1::4]
        th = th + delta[2::4]
        log_s = np.clip(log_s + delta[3::4], -0.025, 0.025)

    return tx, ty, th, log_s


def _solve_photometric_leveling(coords, thumbs, ds_photo, active_edges, W, H):
    """
    Estimate smooth intra-tile flat-field/vignetting correction plus per-tile multiplicative
    gain and additive offset across all aligned seam overlaps so tone and contrast jumps
    between scanned tiles disappear seamlessly.
    """
    N = len(coords)
    node_idx = {rc: i for i, rc in enumerate(coords)}
    th_s, tw_s = thumbs[coords[0]].shape[:2]

    # 1. Intra-tile flat-field / scanner vignetting estimation across tile stack
    inv_flat_small = None
    inv_flat_full = None
    if N >= 6:
        norm_stack = []
        for rc in coords:
            t = thumbs[rc]
            med = float(np.median(t))
            if med >= 12.0:
                norm_stack.append(t / med)
        if len(norm_stack) >= 6:
            med_field = np.median(np.stack(norm_stack, axis=0), axis=0).astype(np.float32)
            sig = max(3.0, min(tw_s, th_s) * 0.10)
            smooth_field = cv.GaussianBlur(med_field, (0, 0), sigmaX=sig, sigmaY=sig)
            mean_f = float(np.mean(smooth_field))
            if mean_f > 1e-3:
                smooth_field = np.clip(smooth_field / mean_f, 0.72, 1.38)
                inv_flat_small = (1.0 / smooth_field).astype(np.float32)
                inv_flat_full = cv.resize(inv_flat_small, (W, H), interpolation=cv.INTER_LINEAR)

    corr_thumbs = {
        rc: (thumbs[rc] * inv_flat_small if inv_flat_small is not None else thumbs[rc])
        for rc in coords
    }

    # 2. Extract matched overlap statistics (dark floor p15, mean, bright ceiling p90)
    seam_stats = []
    for u, v, _kind, mx, my, msc in active_edges:
        dx_s = int(round(mx / ds_photo))
        dy_s = int(round(my / ds_photo))
        ax0 = max(1, dx_s + 1)
        ax1 = min(tw_s - 1, tw_s + dx_s - 1)
        ay0 = max(1, dy_s + 1)
        ay1 = min(th_s - 1, th_s + dy_s - 1)
        bx0 = ax0 - dx_s
        bx1 = ax1 - dx_s
        by0 = ay0 - dy_s
        by1 = ay1 - dy_s
        if (
            ax1 - ax0 < 2
            or ay1 - ay0 < 2
            or bx0 < 0
            or by0 < 0
            or bx1 > tw_s
            or by1 > th_s
        ):
            continue
        ov_u = corr_thumbs[u][ay0:ay1, ax0:ax1]
        ov_v = corr_thumbs[v][by0:by1, bx0:bx1]
        if ov_u.size < 8 or ov_u.shape != ov_v.shape:
            continue
        p15_u, p90_u = np.percentile(ov_u, [15, 90])
        p15_v, p90_v = np.percentile(ov_v, [15, 90])
        mu_u = float(np.mean(ov_u))
        mu_v = float(np.mean(ov_v))
        seam_stats.append((node_idx[u], node_idx[v], float(max(0.2, msc)), mu_u, mu_v, float(p90_u - p15_u), float(p90_v - p15_v)))

    if not seam_stats or N <= 1:
        return inv_flat_full, np.ones(N, dtype=np.float64), np.zeros(N, dtype=np.float64)

    # 3. Global log-gain least-squares (equalizes local contrast span across seams)
    g_rows = []
    g_rhs = []
    for iu, iv, w, _mu_u, _mu_v, sp_u, sp_v in seam_stats:
        if sp_u >= 8.0 and sp_v >= 8.0:
            ratio = float(np.clip(sp_v / sp_u, 0.45, 2.20))
            row = np.zeros(N, dtype=np.float64)
            row[iu] = w
            row[iv] = -w
            g_rows.append(row)
            g_rhs.append(w * math.log(ratio))

    if g_rows:
        for i in range(N):
            reg = np.zeros(N, dtype=np.float64)
            reg[i] = 0.08
            g_rows.append(reg)
            g_rhs.append(0.0)
        mean_c = np.full(N, 10.0 / N, dtype=np.float64)
        g_rows.append(mean_c)
        g_rhs.append(0.0)
        log_g, _, _, _ = np.linalg.lstsq(np.vstack(g_rows), np.asarray(g_rhs, dtype=np.float64), rcond=None)
        log_g -= float(np.mean(log_g))
        gains = np.clip(np.exp(log_g), 0.55, 1.85)
    else:
        gains = np.ones(N, dtype=np.float64)

    # 4. Global additive offset least-squares (equalizes background/mean grey tone across seams)
    o_rows = []
    o_rhs = []
    for iu, iv, w, mu_u, mu_v, _sp_u, _sp_v in seam_stats:
        row = np.zeros(N, dtype=np.float64)
        row[iu] = w
        row[iv] = -w
        o_rows.append(row)
        o_rhs.append(w * (gains[iv] * mu_v - gains[iu] * mu_u))

    for i in range(N):
        reg = np.zeros(N, dtype=np.float64)
        reg[i] = 0.05
        o_rows.append(reg)
        o_rhs.append(0.0)
    o_rows.append(np.full(N, 10.0 / N, dtype=np.float64))
    o_rhs.append(0.0)
    offsets, _, _, _ = np.linalg.lstsq(np.vstack(o_rows), np.asarray(o_rhs, dtype=np.float64), rcond=None)
    offsets -= float(np.mean(offsets))
    offsets = np.clip(offsets, -65.0, 65.0)

    return inv_flat_full, gains, offsets


def _normalize_mosaic_local_contrast(img_bgr, block_px=192):
    """
    Smoothly level macro grey-tone and contrast variations across an entire stitched mosaic
    using interpolated local dark-floor (12th pct) and bright-ceiling (96th pct) envelopes.
    Preserves crisp edges and color tint without amplifying noise in empty dark margins.
    """
    H, W = img_bgr.shape[:2]
    gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    ds = max(4, min(32, block_px // 16))
    sh, sw = max(4, H // ds), max(4, W // ds)
    small = cv.resize(gray, (sw, sh), interpolation=cv.INTER_AREA).astype(np.float32)

    k = max(5, int(round(block_px / ds)) | 1)
    kern = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    sig = max(2.0, 0.45 * k)

    floor_s = cv.GaussianBlur(cv.morphologyEx(small, cv.MORPH_OPEN, kern), (0, 0), sig)
    ceil_s = cv.GaussianBlur(cv.morphologyEx(small, cv.MORPH_CLOSE, kern), (0, 0), sig)
    span_s = np.maximum(0.0, ceil_s - floor_s)
    active = span_s[span_s > 6.0]
    target_span = float(np.percentile(active, 80)) if active.size > 0 else 160.0
    target_floor = float(np.percentile(floor_s, 20))
    min_safe_span = max(18.0, 0.22 * target_span)

    gain_s = np.clip(target_span / np.maximum(min_safe_span, span_s), 0.55, 3.20).astype(np.float32)
    gain_s = cv.GaussianBlur(gain_s, (0, 0), max(1.5, 0.30 * k))

    for ch in range(img_bgr.shape[2]):
        c_full = img_bgr[:, :, ch]
        for y0 in range(0, H, 2048):
            y1 = min(H, y0 + 2048)
            bh = y1 - y0
            # Upsample smooth floor & gain only for current horizontal strip (low RAM)
            M_up = np.array([[1.0 / ds, 0.0, 0.0], [0.0, 1.0 / ds, float(y0) / ds]], dtype=np.float64)
            fl_strip = cv.warpAffine(floor_s, M_up, (W, bh), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE)
            gn_strip = cv.warpAffine(gain_s, M_up, (W, bh), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE)
            leveled = (c_full[y0:y1].astype(np.float32) - fl_strip) * gn_strip + target_floor
            c_full[y0:y1] = np.clip(leveled, 0.0, 255.0).astype(np.uint8)
    return img_bgr


def stitch_directory(
    input_dir,
    output_path,
    *,
    max_overlap_frac=0.35,
    max_drift_frac=0.28,
    auto_level=True,
    equalize_tones=True,
    normalize_contrast=False,
    jpeg_quality=95,
    threads=8,
    save_metadata_path=None,
):
    """
    Align and stitch all ``y-x.<ext>`` tiles in ``input_dir`` and write ``output_path``.
    Returns a dictionary of alignment diagnostics and output dimensions.
    """
    t_start = time.perf_counter()
    tiles = discover_tiles(input_dir)
    coords = sorted(tiles.keys())
    rows = sorted({r for r, _ in coords})
    cols = sorted({c for _, c in coords})

    sample_bgr = cv.imread(str(tiles[coords[0]]), cv.IMREAD_COLOR)
    if sample_bgr is None:
        raise RuntimeError(f"Failed to read image: {tiles[coords[0]]}")
    H, W = sample_bgr.shape[:2]
    print(f"Discovered {len(coords)} tiles ({len(rows)} rows x {len(cols)} cols), tile size {W}x{H}")

    # 1. Load grayscale + high-pass filter in parallel for illumination-invariant correlation
    ds_photo = max(4, min(W, H) // 96)
    tw_s, th_s = max(8, W // ds_photo), max(8, H // ds_photo)

    def _load_hp(rc):
        im = cv.imread(str(tiles[rc]), cv.IMREAD_GRAYSCALE)
        if im is None:
            raise RuntimeError(f"Failed to load tile {tiles[rc]}")
        if im.shape[:2] != (H, W):
            raise ValueError(f"Tile {tiles[rc]} has shape {im.shape[:2]}, expected {(H, W)}")
        im_f = im.astype(np.float32)
        bg_med = float(np.percentile(im_f, 20))
        hp = im_f - cv.GaussianBlur(im_f, (0, 0), 21.0)
        thumb = cv.resize(im_f, (tw_s, th_s), interpolation=cv.INTER_AREA)
        return rc, hp, bg_med, thumb

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        loaded = list(ex.map(_load_hp, coords))

    hp_imgs = {rc: hp for rc, hp, _, _ in loaded}
    photo_thumbs = {rc: thm for rc, _, _, thm in loaded}
    dark_bg_val = int(round(float(np.median([bg for _, _, bg, _ in loaded]))))

    # 2. Compute cropped-strip full-overlap ZNCC surfaces for all adjacent pairs
    max_ov_x = max(64, min(W - 16, int(round(W * max_overlap_frac))))
    min_ov_x = 6
    max_lat_y = max(48, min(H // 2, int(round(H * 0.15))))

    max_ov_y = max(64, min(H - 16, int(round(H * max_overlap_frac))))
    min_ov_y = 6
    max_lat_x = max(64, min(W // 2, int(round(W * max_drift_frac))))

    h_dxv = np.arange(W - max_ov_x, W - min_ov_x + 1, dtype=np.int32)
    h_dyv = np.arange(-max_lat_y, max_lat_y + 1, dtype=np.int32)
    v_dxv = np.arange(-max_lat_x, max_lat_x + 1, dtype=np.int32)
    v_dyv = np.arange(H - max_ov_y, H - min_ov_y + 1, dtype=np.int32)

    tile_set = set(coords)
    h_pairs = [(r, c) for r, c in coords if (r, c + 1) in tile_set]
    v_pairs = [(r, c) for r, c in coords if (r + 1, c) in tile_set]

    def _proc_h(rc):
        r, c = rc
        z = _zncc_surface_cropped(
            hp_imgs[(r, c)][:, W - max_ov_x :],
            hp_imgs[(r, c + 1)][:, :max_ov_x],
            h_dxv, h_dyv, W - max_ov_x, 0,
        )
        return rc, z, _extract_peaks(z, h_dxv, h_dyv)

    def _proc_v(rc):
        r, c = rc
        z = _zncc_surface_cropped(
            hp_imgs[(r, c)][H - max_ov_y :, :],
            hp_imgs[(r + 1, c)][:max_ov_y, :],
            v_dxv, v_dyv, 0, H - max_ov_y,
        )
        return rc, z, _extract_peaks(z, v_dxv, v_dyv)

    t_corr = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        h_out = list(ex.map(_proc_h, h_pairs))
        v_out = list(ex.map(_proc_v, v_pairs))

    edges = []
    for rc, z, pks in h_out:
        p1 = pks[0][2] if pks else 0.0
        p2 = pks[1][2] if len(pks) > 1 else 0.0
        edges.append((rc, (rc[0], rc[1] + 1), "H", z, h_dxv, h_dyv, pks, p1 * max(0.001, p1 - p2)))
    for rc, z, pks in v_out:
        p1 = pks[0][2] if pks else 0.0
        p2 = pks[1][2] if len(pks) > 1 else 0.0
        edges.append((rc, (rc[0] + 1, rc[1]), "V", z, v_dxv, v_dyv, pks, p1 * max(0.001, p1 - p2)))
    print(f"Computed {len(edges)} pairwise ZNCC surfaces in {time.perf_counter() - t_corr:.2f}s")

    # 3. Multi-peak 2x2 quad loop-closure disambiguation
    edge_by_uv = {(e[0], e[1]): i for i, e in enumerate(edges)}
    edge_votes = {i: np.zeros(len(edges[i][6]), dtype=np.float64) for i in range(len(edges))}

    for r, c in coords:
        k_ht = ((r, c), (r, c + 1))
        k_hb = ((r + 1, c), (r + 1, c + 1))
        k_vl = ((r, c), (r + 1, c))
        k_vr = ((r, c + 1), (r + 1, c + 1))
        if not (k_ht in edge_by_uv and k_hb in edge_by_uv and k_vl in edge_by_uv and k_vr in edge_by_uv):
            continue
        i_ht, i_hb, i_vl, i_vr = edge_by_uv[k_ht], edge_by_uv[k_hb], edge_by_uv[k_vl], edge_by_uv[k_vr]
        p_ht, p_hb, p_vl, p_vr = edges[i_ht][6], edges[i_hb][6], edges[i_vl][6], edges[i_vr][6]

        best_sc = -1e9
        best_idx = None
        for a, (htx, hty, sht) in enumerate(p_ht[:6]):
            for b, (hbx, hby, shb) in enumerate(p_hb[:6]):
                for g, (vlx, vly, svl) in enumerate(p_vl[:8]):
                    rx, ry = vlx + hbx - htx, vly + hby - hty
                    for d_i, (vrx, vry, svr) in enumerate(p_vr[:8]):
                        e2 = (vrx - rx) ** 2 + (vry - ry) ** 2
                        if e2 <= 72.25:  # <= 8.5 px loop closure
                            sc = sht + shb + svl + svr - 0.015 * e2
                            if sc > best_sc:
                                best_sc = sc
                                best_idx = (a, b, g, d_i)
        if best_idx is not None:
            a, b, g, d_i = best_idx
            edge_votes[i_ht][a] += best_sc
            edge_votes[i_hb][b] += best_sc
            edge_votes[i_vl][g] += best_sc
            edge_votes[i_vr][d_i] += best_sc

    # 4. Initial global solve using ALL quad-verified edges simultaneously (zero spanning-tree drift!)
    #    plus MST fallback edges ONLY if needed to connect any isolated border tile.
    N = len(coords)
    node_idx = {rc: i for i, rc in enumerate(coords)}

    parent = list(range(N))
    def _uf_find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    init_rows = []
    init_rx = []
    init_ry = []

    verified_edges = []
    unverified_edges = []
    for i, (u, v, kind, z, dxv, dyv, pks, conf) in enumerate(edges):
        vt = edge_votes[i]
        if len(vt) > 0 and np.max(vt) > 0:
            k = int(np.argmax(vt))
            verified_edges.append((float(np.max(vt)), u, v, pks[k]))
        else:
            unverified_edges.append((conf, u, v, pks[0]))

    # Add ALL quad-verified edges whose winning peak has strong ZNCC (>= 0.65) directly to initial least-squares!
    for vote_sum, u, v, pk in sorted(verified_edges, key=lambda x: x[0], reverse=True):
        if pk[2] < 0.65:
            unverified_edges.append((vote_sum * 0.01, u, v, pk))
            continue
        iu, iv = node_idx[u], node_idx[v]
        sw = float(max(0.2, pk[2]))
        row = np.zeros(N, dtype=np.float64)
        row[iv] = sw
        row[iu] = -sw
        init_rows.append(row)
        init_rx.append(sw * pk[0])
        init_ry.append(sw * pk[1])
        ru, rv = _uf_find(iu), _uf_find(iv)
        if ru != rv:
            parent[rv] = ru

    # Ensure 100% graph connectivity using highest-confidence fallback edges if any node was unverified
    for prio, u, v, pk in sorted(unverified_edges, key=lambda x: x[0], reverse=True):
        iu, iv = node_idx[u], node_idx[v]
        ru, rv = _uf_find(iu), _uf_find(iv)
        if ru != rv:
            parent[rv] = ru
            sw = 0.5
            row = np.zeros(N, dtype=np.float64)
            row[iv] = sw
            row[iu] = -sw
            init_rows.append(row)
            init_rx.append(sw * pk[0])
            init_ry.append(sw * pk[1])

    anc = np.zeros(N, dtype=np.float64)
    anc[0] = 100.0
    init_rows.append(anc)
    init_rx.append(0.0)
    init_ry.append(0.0)

    init_mat = np.vstack(init_rows)
    sx, _, _, _ = np.linalg.lstsq(init_mat, np.asarray(init_rx), rcond=None)
    sy, _, _, _ = np.linalg.lstsq(init_mat, np.asarray(init_ry), rcond=None)
    pos = {rc: np.array([sx[i], sy[i]], dtype=np.float64) for i, rc in enumerate(coords)}

    # Local ZNCC window refinement + Huber IRLS translation solve (auto-drops non-overlapping gaps!)
    active_edges = []
    skipped_gaps = []
    for it in range(4):
        rows_A, rhs_x, rhs_y = [], [], []
        active_edges = []
        skipped_gaps = []
        win_rad = 18 if it == 0 else 12

        for u, v, kind, z, dxv, dyv, pks, conf in edges:
            pred = pos[v] - pos[u]
            if (kind == "H" and pred[0] > W - 8) or (kind == "V" and pred[1] > H - 8):
                skipped_gaps.append((u, v, float(pred[0]), float(pred[1])))
                continue

            ix0 = max(0, int(np.searchsorted(dxv, pred[0] - win_rad)))
            ix1 = min(len(dxv), int(np.searchsorted(dxv, pred[0] + win_rad, side="right")))
            iy0 = max(0, int(np.searchsorted(dyv, pred[1] - win_rad)))
            iy1 = min(len(dyv), int(np.searchsorted(dyv, pred[1] + win_rad, side="right")))
            if ix0 >= ix1 or iy0 >= iy1:
                continue

            sub_z = z[iy0:iy1, ix0:ix1]
            liy, lix = divmod(int(np.argmax(sub_z)), sub_z.shape[1])
            mx, my, msc = _subpixel_peak_2d(z, dxv, dyv, iy0 + liy, ix0 + lix)
            if msc < 0.45:
                continue

            res_mag = math.hypot(mx - pred[0], my - pred[1])
            huber = 1.0 if (it == 0 or res_mag <= 2.0) else (2.0 / res_mag)
            sw = math.sqrt(max(0.05, (msc ** 2) * huber))

            row = np.zeros(N, dtype=np.float64)
            row[node_idx[v]] = sw
            row[node_idx[u]] = -sw
            rows_A.append(row)
            rhs_x.append(sw * mx)
            rhs_y.append(sw * my)
            active_edges.append((u, v, kind, mx, my, msc))

        anc = np.zeros(N, dtype=np.float64)
        anc[0] = 100.0
        rows_A.append(anc)
        rhs_x.append(0.0)
        rhs_y.append(0.0)
        sx, _, _, _ = np.linalg.lstsq(np.vstack(rows_A), np.asarray(rhs_x), rcond=None)
        sy, _, _, _ = np.linalg.lstsq(np.vstack(rows_A), np.asarray(rhs_y), rcond=None)
        pos = {rc: np.array([sx[i], sy[i]], dtype=np.float64) for i, rc in enumerate(coords)}

    if skipped_gaps:
        print(
            f"Bridged {len(skipped_gaps)} non-overlapping gap pair(s) via adjacent rows/cols: "
            + ", ".join(f"{u}->{v} (dx={dx:.1f}, dy={dy:.1f})" for u, v, dx, dy in skipped_gaps)
        )

    # 5. Multi-pass subpixel correspondence + Per-Tile 4-DOF Similarity Gauss-Newton refinement
    cw, ch = W * 0.5, H * 0.5
    tx = np.array([pos[rc][0] + cw for rc in coords], dtype=np.float64)
    ty = np.array([pos[rc][1] + ch for rc in coords], dtype=np.float64)
    th = np.zeros(N, dtype=np.float64)
    log_s = np.zeros(N, dtype=np.float64)

    centered_corrs = []
    for sr_cur in (18, 10, 6):
        raw_corrs = _collect_split_half_correspondences(
            hp_imgs, active_edges, tx, ty, th, log_s, node_idx, W, H, sr=sr_cur
        )
        centered_corrs = [
            (u, v, xa - cw, ya - ch, xb - cw, yb - ch, w0)
            for u, v, xa, ya, xb, yb, w0 in raw_corrs
        ]
        tx, ty, th, log_s = _solve_similarity_gauss_newton(
            coords, centered_corrs, active_edges, tx, ty, th, log_s, iterations=6
        )

    # Normalize mean scale to 1.0 so output resolution matches native tile pixel pitch
    scales = np.exp(log_s)
    mean_scale = float(np.mean(scales))
    if mean_scale > 1e-6:
        tx /= mean_scale
        ty /= mean_scale
        scales /= mean_scale
        log_s = np.log(scales)

    a_sim = scales * np.cos(th)
    b_sim = scales * np.sin(th)

    # Measure final subpixel seam alignment residuals
    rig_errs = []
    for u, v, dxa, dya, dxb, dyb, _ in centered_corrs:
        iu, iv = node_idx[u], node_idx[v]
        Xu = tx[iu] + a_sim[iu] * dxa - b_sim[iu] * dya
        Yu = ty[iu] + b_sim[iu] * dxa + a_sim[iu] * dya
        Xv = tx[iv] + a_sim[iv] * dxb - b_sim[iv] * dyb
        Yv = ty[iv] + b_sim[iv] * dxb + a_sim[iv] * dyb
        rig_errs.append(math.hypot(Xu - Xv, Yu - Yv))

    med_err = float(np.median(rig_errs)) if rig_errs else 0.0
    p95_err = float(np.percentile(rig_errs, 95)) if rig_errs else 0.0
    max_err = float(np.max(rig_errs)) if rig_errs else 0.0
    print(
        f"Similarity alignment ({len(centered_corrs)} seam checkpoints, "
        f"scale range {float(np.min(scales)):.4f}..{float(np.max(scales)):.4f}): "
        f"median={med_err:.3f}px, p95={p95_err:.3f}px, max={max_err:.3f}px"
    )

    # Optional global wordline auto-leveling so ROM rows/columns sit straight in Rompar
    if auto_level:
        step_sample = max(1, len(coords) // 12)
        sample_keys = coords[::step_sample]
        th_est = np.arctan2(b_sim, a_sim)
        world_angles = []
        for k in sample_keys:
            alpha_k = math.radians(_estimate_wordline_angle_deg(hp_imgs, [k]))
            world_angles.append(alpha_k + float(th_est[node_idx[k]]))
        global_rot = -float(np.median(world_angles))
        cg, sg = math.cos(global_rot), math.sin(global_rot)
        tx, ty = cg * tx - sg * ty, sg * tx + cg * ty
        a_sim, b_sim = cg * a_sim - sg * b_sim, sg * a_sim + cg * b_sim
        print(f"Applied global ROM wordline auto-leveling ({math.degrees(global_rot):+.3f} deg)")

    # Free correlation grayscale buffers before full-color mosaic assembly
    hp_imgs.clear()

    inv_flat_full = None
    tile_gains = np.ones(N, dtype=np.float64)
    tile_offsets = np.zeros(N, dtype=np.float64)
    if equalize_tones:
        inv_flat_full, tile_gains, tile_offsets = _solve_photometric_leveling(
            coords, photo_thumbs, ds_photo, active_edges, W, H
        )
        print(
            f"Photometric seam leveling: gain range {float(np.min(tile_gains)):.3f}..{float(np.max(tile_gains)):.3f}, "
            f"offset range {float(np.min(tile_offsets)):+.1f}..{float(np.max(tile_offsets)):+.1f}"
            + (" (+ flat-field vignetting correction)" if inv_flat_full is not None else "")
        )
    photo_thumbs.clear()

    # 6. Compute bounding canvas and per-tile 2x3 affine matrices + bounding boxes
    corners_local = np.array([[-cw, -ch], [W - cw, -ch], [W - cw, H - ch], [-cw, H - ch]], dtype=np.float64)

    all_wx = []
    all_wy = []
    for i in range(N):
        wx = tx[i] + a_sim[i] * corners_local[:, 0] - b_sim[i] * corners_local[:, 1]
        wy = ty[i] + b_sim[i] * corners_local[:, 0] + a_sim[i] * corners_local[:, 1]
        all_wx.append(wx)
        all_wy.append(wy)

    min_x = math.floor(float(np.min(all_wx)))
    min_y = math.floor(float(np.min(all_wy)))
    max_x = math.ceil(float(np.max(all_wx)))
    max_y = math.ceil(float(np.max(all_wy)))

    tx = tx - min_x
    ty = ty - min_y
    canvas_w = int(max_x - min_x)
    canvas_h = int(max_y - min_y)
    print(f"Assembling output mosaic: {canvas_w} x {canvas_h} ({canvas_w * canvas_h / 1e6:.1f} MP)...")

    # Precompute sharp-center distance weight template (favors crisp interior over lens-vignetted borders)
    dx_edge = np.minimum(np.arange(W, dtype=np.float32), np.arange(W - 1, -1, -1, dtype=np.float32)) + 1.0
    dy_edge = np.minimum(np.arange(H, dtype=np.float32), np.arange(H - 1, -1, -1, dtype=np.float32)) + 1.0
    dist_2d = np.minimum(dy_edge[:, None], dx_edge[None, :])
    # Cap interior plateau at 96px and raise to 4th power for crisp narrow midline feathering
    weight_tpl = (np.minimum(dist_2d, 96.0) / 96.0) ** 4 + 1e-5

    tile_specs = []
    for i, rc in enumerate(coords):
        wx = tx[i] + a_sim[i] * corners_local[:, 0] - b_sim[i] * corners_local[:, 1]
        wy = ty[i] + b_sim[i] * corners_local[:, 0] + a_sim[i] * corners_local[:, 1]
        bx0 = max(0, int(math.floor(float(np.min(wx)))) - 1)
        by0 = max(0, int(math.floor(float(np.min(wy)))) - 1)
        bx1 = min(canvas_w, int(math.ceil(float(np.max(wx)))) + 1)
        by1 = min(canvas_h, int(math.ceil(float(np.max(wy)))) + 1)
        # World X = a*x - b*y + (tx - a*cw + b*ch)
        m02 = tx[i] - a_sim[i] * cw + b_sim[i] * ch
        m12 = ty[i] - b_sim[i] * cw - a_sim[i] * ch
        tile_specs.append((rc, bx0, by0, bx1, by1, float(a_sim[i]), float(b_sim[i]), float(m02), float(m12)))

    # 7. Memory-efficient horizontal strip compositing (peak accumulator ~350 MB even on 250+ MP images)
    out_img = np.full((canvas_h, canvas_w, 3), dark_bg_val, dtype=np.uint8)
    strip_h = 2048

    for sy0 in range(0, canvas_h, strip_h):
        sy1 = min(canvas_h, sy0 + strip_h)
        sh = sy1 - sy0
        acc_rgb = np.zeros((sh, canvas_w, 3), dtype=np.float32)
        acc_w = np.zeros((sh, canvas_w), dtype=np.float32)

        overlapping = [sp for sp in tile_specs if sp[4] > sy0 and sp[2] < sy1]
        for rc, bx0, by0, bx1, by1, ct, st, m02, m12 in overlapping:
            uy0 = max(sy0, by0)
            uy1 = min(sy1, by1)
            uw = bx1 - bx0
            uh = uy1 - uy0
            if uw <= 0 or uh <= 0:
                continue

            bgr = cv.imread(str(tiles[rc]), cv.IMREAD_COLOR)
            if equalize_tones:
                i_tile = node_idx[rc]
                g_val = float(tile_gains[i_tile])
                o_val = float(tile_offsets[i_tile])
                if inv_flat_full is not None:
                    bgr_f = bgr.astype(np.float32) * (inv_flat_full[:, :, None] * g_val) + o_val
                elif abs(g_val - 1.0) > 1e-3 or abs(o_val) > 0.1:
                    bgr_f = bgr.astype(np.float32) * g_val + o_val
                else:
                    bgr_f = None
                if bgr_f is not None:
                    bgr = np.clip(bgr_f, 0.0, 255.0).astype(np.uint8)
            M = np.array([[ct, -st, m02 - bx0], [st, ct, m12 - uy0]], dtype=np.float64)

            warped_bgr = cv.warpAffine(
                bgr, M, (uw, uh),
                flags=cv.INTER_CUBIC,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            warped_w = cv.warpAffine(
                weight_tpl, M, (uw, uh),
                flags=cv.INTER_LINEAR,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=0.0,
            )

            # Zero out border ring (1px) where cubic interpolation blends into outside-tile 0
            mask_valid = warped_w > 1.5e-5
            if not np.any(mask_valid):
                continue
            w_clean = np.where(mask_valid, warped_w, 0.0)

            dst_y0 = uy0 - sy0
            dst_y1 = dst_y0 + uh
            acc_rgb[dst_y0:dst_y1, bx0:bx1] += warped_bgr.astype(np.float32) * w_clean[:, :, None]
            acc_w[dst_y0:dst_y1, bx0:bx1] += w_clean

        covered = acc_w > 0.0
        if np.any(covered):
            inv_w = np.zeros_like(acc_w)
            inv_w[covered] = 1.0 / acc_w[covered]
            blended = np.clip(acc_rgb * inv_w[:, :, None], 0.0, 255.0).astype(np.uint8)
            strip_view = out_img[sy0:sy1]
            strip_view[covered] = blended[covered]

    if normalize_contrast:
        print("Applying local dynamic-range contrast normalization across mosaic...")
        _normalize_mosaic_local_contrast(out_img)

    out_path = pathlib.Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        ok = cv.imwrite(str(out_path), out_img, [int(cv.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    elif ext == ".png":
        ok = cv.imwrite(str(out_path), out_img, [int(cv.IMWRITE_PNG_COMPRESSION), 3])
    else:
        ok = cv.imwrite(str(out_path), out_img)

    if not ok:
        raise RuntimeError(f"OpenCV failed to write stitched output image to {out_path}")

    elapsed = time.perf_counter() - t_start
    file_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved stitched image to {out_path} ({file_mb:.1f} MB) in {elapsed:.2f}s")

    summary = {
        "input_dir": str(pathlib.Path(input_dir).resolve()),
        "output_path": str(out_path.resolve()),
        "grid_rows": len(rows),
        "grid_cols": len(cols),
        "tile_count": len(coords),
        "tile_width": W,
        "tile_height": H,
        "canvas_width": canvas_w,
        "canvas_height": canvas_h,
        "active_seams": len(active_edges),
        "bridged_gaps": [
            {"from": list(u), "to": list(v), "dx": round(dx, 2), "dy": round(dy, 2)}
            for u, v, dx, dy in skipped_gaps
        ],
        "median_seam_residual_px": round(med_err, 4),
        "p95_seam_residual_px": round(p95_err, 4),
        "max_seam_residual_px": round(max_err, 4),
        "equalize_tones": bool(equalize_tones),
        "normalize_contrast": bool(normalize_contrast),
        "photometric_gain_range": [round(float(np.min(tile_gains)), 4), round(float(np.max(tile_gains)), 4)],
        "photometric_offset_range": [round(float(np.min(tile_offsets)), 2), round(float(np.max(tile_offsets)), 2)],
        "elapsed_seconds": round(elapsed, 2),
    }

    if save_metadata_path:
        meta_p = pathlib.Path(save_metadata_path)
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Assemble overlapping y-x.<ext> microscope ROM tiles into a single aligned image for Rompar."
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing y-x.tif (row-col) tile images",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output stitched image path (default: <input_dir>/stitched.jpg)",
    )
    parser.add_argument(
        "-q", "--quality",
        type=int,
        default=95,
        help="JPEG quality 1-100 when saving .jpg (default: 95)",
    )
    parser.add_argument(
        "--max-overlap",
        type=float,
        default=0.35,
        help="Maximum expected fractional overlap between adjacent tiles (default: 0.35)",
    )
    parser.add_argument(
        "--max-drift",
        type=float,
        default=0.28,
        help="Maximum lateral row-to-row X drift as fraction of tile width (default: 0.28)",
    )
    parser.add_argument(
        "--no-auto-level",
        action="store_true",
        help="Disable automatic global rotation leveling of horizontal ROM wordlines",
    )
    parser.add_argument(
        "--no-equalize",
        action="store_true",
        help="Disable photometric flat-field vignetting and seam gain/offset leveling",
    )
    parser.add_argument(
        "--normalize-contrast",
        action="store_true",
        help="Apply smooth local dynamic-range contrast normalization across the stitched mosaic",
    )
    parser.add_argument(
        "-j", "--threads",
        type=int,
        default=max(4, os.cpu_count() or 4),
        help="Worker threads for tile loading and FFT correlation",
    )
    parser.add_argument(
        "--meta",
        help="Optional path to save alignment diagnostics JSON",
    )

    args = parser.parse_args(argv)
    out_path = args.output
    if not out_path:
        out_path = str(pathlib.Path(args.input_dir) / "stitched.jpg")

    stitch_directory(
        args.input_dir,
        out_path,
        max_overlap_frac=args.max_overlap,
        max_drift_frac=args.max_drift,
        auto_level=not args.no_auto_level,
        equalize_tones=not args.no_equalize,
        normalize_contrast=args.normalize_contrast,
        jpeg_quality=args.quality,
        threads=args.threads,
        save_metadata_path=args.meta,
    )


if __name__ == "__main__":
    main()
