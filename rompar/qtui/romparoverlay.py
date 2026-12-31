import math
import cv2 as cv
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..rompar import _BIN_LUT, _HEX_LUT

# ARGB32_Premultiplied uint32 constants (0xAARRGGBB on little-endian)
ARGB_BLUE = np.uint32(0xFF0000FF)
ARGB_GREEN = np.uint32(0xFF00FF00)
ARGB_RED = np.uint32(0xFFFF0000)
ARGB_WHITE = np.uint32(0xFFFFFFFF)
ARGB_CYAN = np.uint32(0xFF00FFFF)
ARGB_ORANGE = np.uint32(0xFFFF9B00)
ARGB_BLACK = np.uint32(0xFF000000)
ARGB_TRANSPARENT = np.uint32(0x00000000)

QCOLOR_BLUE = QtGui.QColor(0, 0, 255)
QCOLOR_GREEN = QtGui.QColor(0, 255, 0)
QCOLOR_RED = QtGui.QColor(255, 0, 0)
QCOLOR_YELLOW = QtGui.QColor(255, 255, 0)
QCOLOR_WHITE = QtGui.QColor(255, 255, 255)
QCOLOR_CYAN = QtGui.QColor(0, 255, 255)
QCOLOR_ORANGE = QtGui.QColor(255, 155, 0)


class RomparOverlayItem(QtWidgets.QGraphicsItem):
    """
    Viewport-culled, Level-of-Detail (LOD) QGraphicsItem that renders the grid lines,
    handles, bit circles, peephole mask, hex/binary text, and annotations dynamically
    without copying or re-uploading the base ROM image pixmap.
    """

    def __init__(self, romp, graphics_view=None):
        super().__init__()
        self.romp = romp
        self._view = graphics_view
        self.fast_mode = False
        self._bounds = QtCore.QRectF(0, 0, romp.img_width, romp.img_height)

        # Ensure option.exposedRect reflects the actual dirty/exposed viewport area
        self.setFlag(QtWidgets.QGraphicsItem.ItemUsesExtendedStyleOption, True)

        # Reusable 1D uint32 scratch buffer for fast viewport-space stamping
        self._scratch_u32 = np.empty(0, dtype=np.uint32)
        self._ring_stamp_cache = {}
        self._disk_stamp_cache = {}

        # Cached QFont for data layer
        self._cached_font_px = None
        self._cached_font = None

    def boundingRect(self):
        return self._bounds

    def _ensure_scratch(self, total_pixels):
        if self._scratch_u32.size < total_pixels:
            # Over-allocate slightly to avoid frequent reallocations on resize
            alloc = int(total_pixels * 1.25) + 4096
            self._scratch_u32 = np.empty(alloc, dtype=np.uint32)
        return self._scratch_u32[:total_pixels]

    def _get_ring_offsets(self, px_rad, px_thick, px_dilate, px_erode, stride):
        key = (px_rad, px_thick, px_dilate, px_erode, stride)
        cached = self._ring_stamp_cache.get(key)
        if cached is not None:
            return cached

        if len(self._ring_stamp_cache) > 64:
            self._ring_stamp_cache.clear()

        if px_rad < 1:
            d_off = np.array([0], dtype=np.int32)
        elif px_rad == 1:
            d_off = np.array([0, 1, stride, stride + 1], dtype=np.int32)
        else:
            max_r = max(px_rad, px_dilate) + px_thick + 1
            size = 2 * max_r + 1
            mask = np.zeros((size, size), dtype=np.uint8)
            cv.circle(mask, (max_r, max_r), px_rad, 255, px_thick)
            if px_dilate > 0:
                cv.circle(mask, (max_r, max_r), px_dilate, 255, 1)
            if px_erode > 0:
                cv.circle(mask, (max_r, max_r), px_erode, 255, 1)
            dy, dx = np.nonzero(mask)
            d_off = ((dy - max_r) * stride + (dx - max_r)).astype(np.int32)

        self._ring_stamp_cache[key] = d_off
        return d_off

    def _get_disk_offsets(self, px_rad, stride):
        key = (px_rad, stride)
        cached = self._disk_stamp_cache.get(key)
        if cached is not None:
            return cached

        if len(self._disk_stamp_cache) > 32:
            self._disk_stamp_cache.clear()

        if px_rad < 1:
            d_off = np.array([0], dtype=np.int32)
        else:
            max_r = px_rad + 1
            size = 2 * max_r + 1
            mask = np.zeros((size, size), dtype=np.uint8)
            cv.circle(mask, (max_r, max_r), px_rad, 255, -1)
            dy, dx = np.nonzero(mask)
            d_off = ((dy - max_r) * stride + (dx - max_r)).astype(np.int32)

        self._disk_stamp_cache[key] = d_off
        return d_off

    def _get_data_font(self, font_size):
        px = max(6, int(round(22.0 * font_size)))
        if self._cached_font_px != px or self._cached_font is None:
            font = QtGui.QFont("Consolas")
            font.setStyleHint(QtGui.QFont.Monospace)
            font.setPixelSize(px)
            font.setBold(True)
            self._cached_font_px = px
            self._cached_font = font
        return self._cached_font

    def paint(self, painter, option, widget=None):
        romp = self.romp
        cfg = romp.config

        if not (cfg.img_display_grid or cfg.img_display_peephole or cfg.img_display_data or romp.annotate):
            return

        exposed = option.exposedRect.intersected(self._bounds)
        if self._view is not None:
            vp_scene = self._view.mapToScene(self._view.viewport().rect()).boundingRect()
            exposed = exposed.intersected(vp_scene)

        if exposed.isEmpty() or exposed.width() <= 0.0 or exposed.height() <= 0.0:
            return

        lod = QtWidgets.QStyleOptionGraphicsItem.levelOfDetailFromTransform(painter.worldTransform())
        lod = max(float(lod), 1e-4)

        rx0, ry0 = exposed.left(), exposed.top()
        rx1, ry1 = exposed.right(), exposed.bottom()

        geom = romp.get_grid_geometry()

        if cfg.img_display_grid:
            self._paint_grid_lines_and_handles(painter, geom, rx0, ry0, rx1, ry1, lod)
            if not self.fast_mode:
                self._paint_bit_circles(painter, geom, rx0, ry0, rx1, ry1, lod)

        if cfg.img_display_peephole:
            self._paint_peephole(painter, geom, rx0, ry0, rx1, ry1, lod)

        if cfg.img_display_data:
            self._paint_data_text(painter, geom, rx0, ry0, rx1, ry1, lod)

        if romp.annotate:
            self._paint_annotations(painter, rx0, ry0, rx1, ry1, lod)

    def _paint_grid_lines_and_handles(self, painter, geom, rx0, ry0, rx1, ry1, lod):
        romp = self.romp
        H, W = romp.img_height, romp.img_width
        is_grid_mode = romp.mode_is_grid()

        v_starts, v_ends = geom['v_starts'], geom['v_ends']
        v_min, v_max = geom['v_min'], geom['v_max']
        h_starts, h_ends = geom['h_starts'], geom['h_ends']
        h_min, h_max = geom['h_min'], geom['h_max']

        vis_v = np.flatnonzero((v_max >= rx0 - 8.0) & (v_min <= rx1 + 8.0))
        vis_h = np.flatnonzero((h_max >= ry0 - 8.0) & (h_min <= ry1 + 8.0))

        sel_v = romp.selected_indices_v if is_grid_mode else ()
        sel_h = romp.selected_indices_h if is_grid_mode else ()

        blue_lines = []
        red_lines = []

        for idx in vis_v.tolist():
            line = QtCore.QLineF(float(v_starts[idx]), 0.0, float(v_ends[idx]), float(H))
            if is_grid_mode and idx in sel_v:
                red_lines.append(line)
            else:
                blue_lines.append(line)

        for idx in vis_h.tolist():
            line = QtCore.QLineF(0.0, float(h_starts[idx]), float(W), float(h_ends[idx]))
            if is_grid_mode and idx in sel_h:
                red_lines.append(line)
            else:
                blue_lines.append(line)

        pen_w = 1.0 if lod >= 1.0 else 0.0
        if blue_lines:
            painter.setPen(QtGui.QPen(QCOLOR_BLUE, pen_w))
            painter.drawLines(blue_lines)
        if red_lines:
            painter.setPen(QtGui.QPen(QCOLOR_RED, pen_w))
            painter.drawLines(red_lines)

        if not is_grid_mode:
            return

        # Draw handles only when their scene coordinates intersect exposed rect
        painter.setPen(QtCore.Qt.NoPen)
        sel_handle = romp.selected_handle
        top_vis = (ry0 - 8.0 <= 0.0 <= ry1 + 8.0)
        bot_vis = (ry0 - 8.0 <= H <= ry1 + 8.0)
        mid_y = H * 0.5
        mid_v_vis = (sel_handle == 'both') and (ry0 - 8.0 <= mid_y <= ry1 + 8.0)

        if top_vis or bot_vis or mid_v_vis:
            for idx in vis_v.tolist():
                is_sel = idx in sel_v
                sx = float(v_starts[idx])
                ex = float(v_ends[idx])
                if top_vis:
                    if is_sel and sel_handle in ('start', 'both'):
                        r, col = 6.0, QCOLOR_CYAN
                    elif is_sel:
                        r, col = 4.0, QCOLOR_GREEN
                    else:
                        r, col = 2.0, QCOLOR_YELLOW
                    painter.setBrush(col)
                    painter.drawEllipse(QtCore.QPointF(sx, 0.0), r, r)
                if bot_vis:
                    if is_sel and sel_handle in ('end', 'both'):
                        r, col = 6.0, QCOLOR_CYAN
                    elif is_sel:
                        r, col = 4.0, QCOLOR_GREEN
                    else:
                        r, col = 2.0, QCOLOR_YELLOW
                    painter.setBrush(col)
                    painter.drawEllipse(QtCore.QPointF(ex, float(H)), r, r)
                if mid_v_vis and is_sel:
                    mx = sx + (ex - sx) * 0.5
                    painter.setBrush(QCOLOR_GREEN)
                    painter.drawRect(QtCore.QRectF(mx - 4.0, mid_y - 4.0, 8.0, 8.0))

        left_vis = (rx0 - 8.0 <= 0.0 <= rx1 + 8.0)
        right_vis = (rx0 - 8.0 <= W <= rx1 + 8.0)
        mid_x = W * 0.5
        mid_h_vis = (sel_handle == 'both') and (rx0 - 8.0 <= mid_x <= rx1 + 8.0)

        if left_vis or right_vis or mid_h_vis:
            for idx in vis_h.tolist():
                is_sel = idx in sel_h
                sy = float(h_starts[idx])
                ey = float(h_ends[idx])
                if left_vis:
                    if is_sel and sel_handle in ('start', 'both'):
                        r, col = 6.0, QCOLOR_CYAN
                    elif is_sel:
                        r, col = 4.0, QCOLOR_GREEN
                    else:
                        r, col = 2.0, QCOLOR_YELLOW
                    painter.setBrush(col)
                    painter.drawEllipse(QtCore.QPointF(0.0, sy), r, r)
                if right_vis:
                    if is_sel and sel_handle in ('end', 'both'):
                        r, col = 6.0, QCOLOR_CYAN
                    elif is_sel:
                        r, col = 4.0, QCOLOR_GREEN
                    else:
                        r, col = 2.0, QCOLOR_YELLOW
                    painter.setBrush(col)
                    painter.drawEllipse(QtCore.QPointF(float(W), ey), r, r)
                if mid_h_vis and is_sel:
                    my = sy + (ey - sy) * 0.5
                    painter.setBrush(QCOLOR_GREEN)
                    painter.drawRect(QtCore.QRectF(mid_x - 4.0, my - 4.0, 8.0, 8.0))

    def _paint_bit_circles(self, painter, geom, rx0, ry0, rx1, ry1, lod):
        romp = self.romp
        cfg = romp.config
        mg_x, mg_y = geom['mg_x'], geom['mg_y']
        if mg_x.size == 0:
            return

        rad = max(0, int(cfg.radius))
        dilate_val = max(0, int(cfg.dilate))
        erode_val = max(0, int(cfg.erode))
        max_r = rad + dilate_val + 4

        qx0, qy0 = rx0 - max_r, ry0 - max_r
        qx1, qy1 = rx1 + max_r, ry1 + max_r

        col_idx = np.flatnonzero((geom['v_max'] >= qx0) & (geom['v_min'] <= qx1))
        row_idx = np.flatnonzero((geom['h_max'] >= qy0) & (geom['h_min'] <= qy1))
        if col_idx.size == 0 or row_idx.size == 0:
            return

        ix = np.ix_(row_idx, col_idx)
        sub_x = mg_x[ix]
        sub_y = mg_y[ix]
        in_box = (sub_x >= qx0) & (sub_x <= qx1) & (sub_y >= qy0) & (sub_y <= qy1)
        n_vis = int(np.count_nonzero(in_box))
        if n_vis == 0:
            return

        full_data = romp.get_data_array()
        sub_data = full_data[ix]
        if cfg.inverted:
            sub_data = ~sub_data

        m_green = sub_data & in_box
        m_blue = (~sub_data) & in_box
        m_white = None
        m_red = None

        edit_x = romp.Edit_x
        edit_y = romp.Edit_y
        if edit_x >= 0:
            sel_mask = np.zeros(sub_data.shape, dtype=bool)
            col_hits = np.flatnonzero(col_idx == edit_x)
            if col_hits.size > 0:
                sel_mask[:, col_hits[0]] = True
            if 0 <= edit_y < full_data.shape[0] and romp.group_cols > 0:
                row_hits = np.flatnonzero(row_idx == edit_y)
                if row_hits.size > 0:
                    sx = edit_x - (edit_x % romp.group_cols)
                    grp_cols = (col_idx >= sx) & (col_idx < sx + romp.group_cols)
                    sel_mask[row_hits[0], grp_cols] = True

            if np.any(sel_mask):
                m_white = m_green & sel_mask
                m_red = m_blue & sel_mask
                inv_sel = ~sel_mask
                m_green = m_green & inv_sel
                m_blue = m_blue & inv_sel

        m_orange = None
        if getattr(cfg, 'show_low_confidence', True) and romp.low_conf_mask.shape == full_data.shape:
            sub_low = romp.low_conf_mask[ix] & in_box
            if np.any(sub_low):
                m_orange = sub_low
                inv_low = ~sub_low
                m_blue = m_blue & inv_low
                m_green = m_green & inv_low
                if m_red is not None:
                    m_red = m_red & inv_low
                if m_white is not None:
                    m_white = m_white & inv_low

        m_cyan = None
        if cfg.nor_mask_mode and romp.nor_error_mask.shape == full_data.shape:
            sub_err = romp.nor_error_mask[ix] & in_box
            if np.any(sub_err):
                m_cyan = sub_err
                inv_err = ~sub_err
                m_blue = m_blue & inv_err
                m_green = m_green & inv_err
                if m_red is not None:
                    m_red = m_red & inv_err
                if m_white is not None:
                    m_white = m_white & inv_err
                if m_orange is not None:
                    m_orange = m_orange & inv_err

        # Fast path 1: small point count (single-bit click dirty rect, scroll strip, or zoomed-in view)
        if n_vis <= 250 and rad > 0:
            painter.setBrush(QtCore.Qt.NoBrush)
            main_pen_w = 2.0 if (2.0 * lod >= 1.0) else 0.0
            bold_pen_w = 3.0 if (3.0 * lod >= 1.0) else 0.0
            thin_pen_w = 1.0 if (1.0 * lod >= 1.0) else 0.0
            draw_dilate = (dilate_val > 0) and ((rad + dilate_val) * lod >= 3.0)
            draw_erode = (erode_val > 0) and (rad * lod >= 4.0)
            r_dil = float(rad + dilate_val)
            r_ero = float(max(1, rad - erode_val))
            r_main = float(rad)

            qcolor_layers = [
                (m_blue, QCOLOR_BLUE, main_pen_w),
                (m_green, QCOLOR_GREEN, main_pen_w),
                (m_red, QCOLOR_RED, main_pen_w),
                (m_white, QCOLOR_WHITE, main_pen_w),
                (m_orange, QCOLOR_ORANGE, bold_pen_w),
                (m_cyan, QCOLOR_CYAN, bold_pen_w),
            ]
            for mask, qcol, pw_cur in qcolor_layers:
                if mask is None or not np.any(mask):
                    continue
                xs = sub_x[mask].tolist()
                ys = sub_y[mask].tolist()
                painter.setPen(QtGui.QPen(qcol, pw_cur))
                for x, y in zip(xs, ys):
                    painter.drawEllipse(QtCore.QPointF(float(x), float(y)), r_main, r_main)
                if draw_dilate or draw_erode:
                    painter.setPen(QtGui.QPen(qcol, thin_pen_w))
                    if draw_dilate:
                        for x, y in zip(xs, ys):
                            painter.drawEllipse(QtCore.QPointF(float(x), float(y)), r_dil, r_dil)
                    if draw_erode:
                        for x, y in zip(xs, ys):
                            painter.drawEllipse(QtCore.QPointF(float(x), float(y)), r_ero, r_ero)
            return

        # Fast path 2: vectorized 1D uint32 viewport stamp with automatic zoom LOD (strictly isotropic scale)
        sx0 = math.floor(rx0)
        sy0 = math.floor(ry0)
        sw = max(1.0, math.ceil(rx1) - sx0)
        sh = max(1.0, math.ceil(ry1) - sy0)

        iso_scale = min(float(lod), 4096.0 / max(sw, sh, 1.0))
        vp_w = max(1, int(round(sw * iso_scale)))
        vp_h = max(1, int(round(sh * iso_scale)))
        scale_x = vp_w / sw
        scale_y = vp_h / sh
        scale_r = 0.5 * (scale_x + scale_y)

        px_rad = int(round(rad * scale_r))
        px_thick = max(1, min(3, int(round(2.0 * scale_r))))
        px_dilate = int(round((rad + dilate_val) * scale_r)) if (dilate_val > 0 and px_rad >= 3) else 0
        px_erode = max(1, int(round(max(1, rad - erode_val) * scale_r))) if (erode_val > 0 and px_rad >= 4) else 0

        max_px_r = max(px_rad, px_dilate, 1) + px_thick + 1
        pad = max_px_r + 2
        buf_w = vp_w + 2 * pad
        buf_h = vp_h + 2 * pad

        active_u32 = self._ensure_scratch(buf_w * buf_h)
        active_u32.fill(0)

        d_off = self._get_ring_offsets(px_rad, px_thick, px_dilate, px_erode, buf_w)

        argb_layers = [
            (m_blue, ARGB_BLUE),
            (m_green, ARGB_GREEN),
            (m_red, ARGB_RED),
            (m_white, ARGB_WHITE),
            (m_orange, ARGB_ORANGE),
            (m_cyan, ARGB_CYAN),
        ]

        x_lo, x_hi = max_px_r, buf_w - max_px_r
        y_lo, y_hi = max_px_r, buf_h - max_px_r

        for mask, argb_val in argb_layers:
            if mask is None or not np.any(mask):
                continue
            px = ((sub_x[mask] - sx0) * scale_x).astype(np.int32) + pad
            py = ((sub_y[mask] - sy0) * scale_y).astype(np.int32) + pad
            valid = (px >= x_lo) & (px < x_hi) & (py >= y_lo) & (py < y_hi)
            if not np.any(valid):
                continue
            centers = py[valid] * buf_w + px[valid]
            idx = (centers[:, None] + d_off[None, :]).ravel()
            active_u32[idx] = argb_val

        qimg = QtGui.QImage(
            active_u32.data, buf_w, buf_h, buf_w * 4,
            QtGui.QImage.Format_ARGB32_Premultiplied
        )
        painter.drawImage(
            QtCore.QRectF(sx0, sy0, sw, sh),
            qimg,
            QtCore.QRectF(float(pad), float(pad), float(vp_w), float(vp_h))
        )

    def _paint_peephole(self, painter, geom, rx0, ry0, rx1, ry1, lod):
        mg_x, mg_y = geom['mg_x'], geom['mg_y']
        pr = max(1, int(self.romp.config.radius) + 1)

        sx0 = math.floor(rx0)
        sy0 = math.floor(ry0)
        sw = max(1.0, math.ceil(rx1) - sx0)
        sh = max(1.0, math.ceil(ry1) - sy0)

        iso_scale = min(float(lod), 4096.0 / max(sw, sh, 1.0))
        vp_w = max(1, int(round(sw * iso_scale)))
        vp_h = max(1, int(round(sh * iso_scale)))
        scale_x = vp_w / sw
        scale_y = vp_h / sh
        px_pr = max(1, int(round(pr * 0.5 * (scale_x + scale_y))))

        pad = min(px_pr + 2, 64)
        buf_w = vp_w + 2 * pad
        buf_h = vp_h + 2 * pad

        active_u32 = self._ensure_scratch(buf_w * buf_h)
        active_u32.fill(ARGB_BLACK)

        if mg_x.size > 0:
            qx0, qy0 = sx0 - pr - 2, sy0 - pr - 2
            qx1, qy1 = sx0 + sw + pr + 2, sy0 + sh + pr + 2
            col_idx = np.flatnonzero((geom['v_max'] >= qx0) & (geom['v_min'] <= qx1))
            row_idx = np.flatnonzero((geom['h_max'] >= qy0) & (geom['h_min'] <= qy1))
            if col_idx.size > 0 and row_idx.size > 0:
                ix = np.ix_(row_idx, col_idx)
                sub_x = mg_x[ix]
                sub_y = mg_y[ix]
                in_box = (sub_x >= qx0) & (sub_x <= qx1) & (sub_y >= qy0) & (sub_y <= qy1)
                if np.any(in_box):
                    px = ((sub_x[in_box] - sx0) * scale_x).astype(np.int32) + pad
                    py = ((sub_y[in_box] - sy0) * scale_y).astype(np.int32) + pad
                    if px_pr <= 24:
                        max_r = px_pr + 1
                        valid = (px >= max_r) & (px < buf_w - max_r) & (py >= max_r) & (py < buf_h - max_r)
                        if np.any(valid):
                            d_off = self._get_disk_offsets(px_pr, buf_w)
                            centers = py[valid] * buf_w + px[valid]
                            idx = (centers[:, None] + d_off[None, :]).ravel()
                            active_u32[idx] = ARGB_TRANSPARENT
                    else:
                        # Large radius (zoomed in): few visible circles, use cv.circle on alpha mask
                        mask_2d = np.full((buf_h, buf_w), 255, dtype=np.uint8)
                        for x, y in zip(px.tolist(), py.tolist()):
                            cv.circle(mask_2d, (x, y), px_pr, 0, -1)
                        active_u32[:] = (mask_2d.ravel().astype(np.uint32) << np.uint32(24))

        qimg = QtGui.QImage(
            active_u32.data, buf_w, buf_h, buf_w * 4,
            QtGui.QImage.Format_ARGB32_Premultiplied
        )
        painter.drawImage(
            QtCore.QRectF(sx0, sy0, sw, sh),
            qimg,
            QtCore.QRectF(float(pad), float(pad), float(vp_w), float(vp_h))
        )

    def _paint_data_text(self, painter, geom, rx0, ry0, rx1, ry1, lod):
        romp = self.romp
        cfg = romp.config

        # LOD: skip rendering text when characters would be < 4.5 screen pixels tall
        if 22.0 * cfg.font_size * lod < 4.5:
            return

        packed, byte_bit_x = romp.get_packed_bytes()
        if packed.size == 0 or byte_bit_x.size == 0:
            return

        mg_x, mg_y = geom['mg_x'], geom['mg_y']
        n_chars = 8 if cfg.img_display_binary else 2
        margin_x = max(32.0, 20.0 * cfg.font_size * n_chars)
        margin_y = max(24.0, 32.0 * cfg.font_size)

        row_idx = np.flatnonzero((geom['h_max'] >= ry0 - margin_y) & (geom['h_min'] <= ry1 + margin_y))
        if row_idx.size == 0:
            return

        v_min_bytes = geom['v_min'][byte_bit_x]
        v_max_bytes = geom['v_max'][byte_bit_x]
        bc_idx = np.flatnonzero((v_max_bytes >= rx0 - margin_x) & (v_min_bytes <= rx1 + margin_x))
        if bc_idx.size == 0:
            return

        painter.setFont(self._get_data_font(cfg.font_size))
        lut = _BIN_LUT if cfg.img_display_binary else _HEX_LUT
        search_set = set(romp.Search_HEX) if romp.Search_HEX else None

        sel_cols = byte_bit_x[bc_idx]
        cur_color = None

        for r in row_idx.tolist():
            row_vals = packed[r, bc_idx]
            xs = mg_x[r, sel_cols]
            ys = mg_y[r, sel_cols]
            in_span = (xs >= rx0 - margin_x) & (xs <= rx1 + margin_x) & (ys >= ry0 - margin_y) & (ys <= ry1 + margin_y)
            if not np.any(in_span):
                continue
            for val, x, y in zip(row_vals[in_span].tolist(), xs[in_span].tolist(), ys[in_span].tolist()):
                want_yellow = bool(search_set and val in search_set)
                if want_yellow != cur_color:
                    painter.setPen(QCOLOR_YELLOW if want_yellow else QCOLOR_WHITE)
                    cur_color = want_yellow
                painter.drawText(QtCore.QPointF(float(x), float(y)), str(lut[val]))

    def _paint_annotations(self, painter, rx0, ry0, rx1, ry1, lod):
        romp = self.romp
        painter.setBrush(QtCore.Qt.NoBrush)
        default_rad = romp.config.radius + 1
        for (col, row), annotation in romp.annotate.items():
            if not (0 <= col < romp.bit_width and 0 <= row < romp.bit_height):
                continue
            x, y = romp.bitxy_to_imgxy((col, row))
            radius = annotation.get("radius", default_rad)
            if x + radius < rx0 or x - radius > rx1 or y + radius < ry0 or y - radius > ry1:
                continue
            r, g, b = annotation.get("color", (255, 80, 0))
            thickness = annotation.get("thickness", 2)
            pen_w = float(thickness) if (thickness * lod >= 1.0) else 0.0
            painter.setPen(QtGui.QPen(QtGui.QColor(int(r), int(g), int(b)), pen_w))
            painter.drawRect(QtCore.QRectF(float(x - radius), float(y - radius), float(2 * radius), float(2 * radius)))
