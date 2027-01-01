from collections import namedtuple
import cv2 as cv
import os.path
import json
import numpy
import time
import pathlib
import concurrent.futures

BLACK  = (0x00, 0x00, 0x00)
BLUE   = (0xff, 0x00, 0x00)
GREEN  = (0x00, 0xff, 0x00)
RED    = (0x00, 0x00, 0xff)
YELLOW = (0x00, 0xff, 0xff)
WHITE  = (0xff, 0xff, 0xff)
CYAN   = (0xff, 0xff, 0x00)
ORANGE = (0x00, 0x9b, 0xff)

_HEX_LUT = numpy.array([f"{i:02X}" for i in range(256)])
_BIN_LUT = numpy.array([f"{i:08b}" for i in range(256)])

from .history import (History, Command, MoveColumnCommand, MoveRowCommand, 
                      ToggleBitCommand, AddColumnCommand, DeleteColumnCommand, 
                      AddRowCommand, DeleteRowCommand, SetGridCommand)
from .autogrid import (compute_tophat_and_integral, adaptive_classify_bits,
                       auto_detect_rom_grid)


ImgXY = namedtuple('ImgXY', ['x', 'y'])
BitXY = namedtuple('BitXY', ['x', 'y'])

class GridLine:
    def __init__(self, start, end):
        self.start = float(start)
        self.end = float(end)

    def get_at(self, pos, max_pos):
        if max_pos == 0: return self.start
        t = pos / max_pos
        return self.start + (self.end - self.start) * t

    def to_json(self):
        return {"start": self.start, "end": self.end}

    def __repr__(self):
        return f"GridLine({self.start}, {self.end})"

class Rompar(object):
    def mode_is_grid(self):
        return self.is_grid_mode

    def set_grid_mode(self, is_grid_mode):
        self.is_grid_mode = is_grid_mode
        self.grid_dirty = True

    @property
    def Edit_x(self):
         return self.selected_line_v if self.selected_line_v is not None else -1
    @Edit_x.setter
    def Edit_x(self, val):
         self.selected_line_v = val if val >= 0 else None
         
         # Sync with multi-select (Backward compatibility)
         self.selected_indices_v.clear()
         if val >= 0:
             self.selected_indices_v.add(val)
             
         if val >= 0: self.selected_handle = 'both'
         self.grid_dirty = True

    @property
    def Edit_y(self):
         return self.selected_line_h if self.selected_line_h is not None else -1
    @Edit_y.setter
    def Edit_y(self, val):
         self.selected_line_h = val if val >= 0 else None
         
         # Sync with multi-select
         self.selected_indices_h.clear()
         if val >= 0:
             self.selected_indices_h.add(val)

         if val >= 0: self.selected_handle = 'both'
         self.grid_dirty = True

    def select_toggle_v(self, idx):
        if idx in self.selected_indices_v:
            self.selected_indices_v.remove(idx)
            if self.selected_line_v == idx:
                self.selected_line_v = next(iter(self.selected_indices_v)) if self.selected_indices_v else None
        else:
            self.selected_indices_v.add(idx)
            self.selected_line_v = idx
        self.grid_dirty = True

    def select_toggle_h(self, idx):
        if idx in self.selected_indices_h:
            self.selected_indices_h.remove(idx)
            if self.selected_line_h == idx:
                self.selected_line_h = next(iter(self.selected_indices_h)) if self.selected_indices_h else None
        else:
            self.selected_indices_h.add(idx)
            self.selected_line_h = idx
        self.grid_dirty = True

    def __init__(self, config, *, img_fn=None, grid_json=None,
                 group_cols=0, group_rows=0, grid_dir_path=None,
                 annotate=None):
        self.is_grid_mode = False # State flag controlled by UI
        self.img_fn = pathlib.Path(img_fn).expanduser().absolute() \
                      if img_fn else None
        self.config = config
        self.annotate = annotate
        
        # Allow skipping of process_target_image if nothing changed.
        self.__process_cache = None

        # Pixels between cols and rows
        self.step_x, self.step_y = (0, 0)
        # Number of rows/cols per bit grouping
        self.group_cols, self.group_rows = (group_cols, group_rows)

        self.Search_HEX = None

        # Selection state for skew edition
        self.selected_line_v = None
        self.selected_line_h = None
        self.selected_indices_v = set()
        self.selected_indices_h = set()
        self.selected_handle = 'both' # 'start', 'end', 'both'



        # Global
        self._grid_lines_v = [] # Vertical lines (stored as x positions)
        self._grid_lines_h = [] # Horizontal lines (stored as y positions)

        # Version counters and geometry/packing caches for fast scene overlay rendering
        self.target_version = 0
        self.geom_version = 0
        self.data_version = 0
        self._geom_cache = None
        self._packed_cache_key = None
        self._packed_cache_val = None

        # Caching flags (kept for backward compatibility with headless render_image)
        self.grid_dirty = True
        self.data_dirty = True

        if grid_json:
            self.load_json(grid_json, grid_dir_path)

        # Then need critical args
        if not self.img_fn:
            raise Exception("Filename required")
        if not self.group_cols:
            raise Exception("cols required")
        if not self.group_rows:
            raise Exception("rows required")

        #load img as numpy ndarray dimensions (height, width, channels)
        self.img_original = cv.imread(str(self.img_fn), cv.IMREAD_COLOR)
        assert self.img_original is not None, "Failed to load %s" % (self.img_fn,)
        print ('Image is %dx%d; %d channels' %
               (self.img_width, self.img_height, self.img_channels))

        # Image buffers: keep single-channel target mask + integral image to save ~70% RAM.
        # Full 3-channel overlay buffers are allocated lazily only if headless render_image() is called.
        self.img_target_mask = numpy.zeros(self.img_original.shape[:2], numpy.uint8)
        self._target_integral = None
        self._tophat_cache_r = None
        self._tophat_integral = None
        self._img_target_3ch = None
        self._img_grid = None
        self._img_peephole = None
        self._img_data_cache = None

        self.is_grid_mode = False
        self.history = History()
        self.executor = None

        self.__process_target_image()

        self.__data = numpy.zeros((self.bit_height, self.bit_width), dtype=bool)
        self.nor_error_mask = numpy.zeros((self.bit_height, self.bit_width), dtype=bool)
        self.low_conf_mask = numpy.zeros((self.bit_height, self.bit_width), dtype=bool)
        self.bit_confidence = numpy.ones((self.bit_height, self.bit_width), dtype=numpy.float32)

        if not (grid_json and grid_json.get('data') and
                self.__parse_grid_bit_data(grid_json['data'])):
            self.read_data()
        else:
            self.refresh_confidence_scores()
            if self.config.nor_mask_mode:
                self.update_nor_errors()

    def load_json(self, grid_json, grid_dir_path):
        if self.img_fn is None:
            # TODO: If absolute paths are supported in the json
            # file, then saving the grid file should probably not
            # write in a relative path. For now, all img_fn paths
            # should be relative.
            self.img_fn = pathlib.Path(grid_json.get('img_fn'))
            if not self.img_fn.is_absolute():
                # Eventually, it would be nice if this class was
                # unaware of the file system so it can be used
                # with any data source (Files, Databases, etc) in
                # any system configuration (desktop, web backend,
                # etc). But that is not the case yet, so the
                # current grid file's directory is necessary to
                # calculate the relative path of img_fn when
                # saving and loading a grid's configuration.
                self.img_fn = grid_dir_path / self.img_fn
                self.img_fn = self.img_fn.resolve()
        if not self.group_cols:
            self.group_cols = grid_json.get('group_cols')
            self.group_rows = grid_json.get('group_rows')

        def parse_legacy_list(l):
             res = []
             for item in l:
                  if isinstance(item, (int, float)):
                       res.append(GridLine(item, item))
                  elif isinstance(item, dict):
                       res.append(GridLine(item['start'], item['end']))
             return res
        
        # Use existing JSON keys 'grid_points_x' for backward compatibility
        self._grid_lines_v = parse_legacy_list(grid_json.get('grid_points_x', []))
        self._grid_lines_v.sort(key=lambda l: l.start)

        self._grid_lines_h = parse_legacy_list(grid_json.get('grid_points_y', []))
        self._grid_lines_h.sort(key=lambda l: l.start)
        self._invalidate_geometry()

        self.config.update(grid_json['config'])

        print ('Grid points: %d x, %d y' % (len(self._grid_lines_v),
                                            len(self._grid_lines_h)))

        if len(self._grid_lines_v) > 1 and self.group_cols > 1:
            self.step_x = (self._grid_lines_v[self.group_cols - 1].start -
                           self._grid_lines_v[0].start) / \
                          (self.group_cols - 1)
        if len(self._grid_lines_h) > 1 and self.group_rows > 1:
            self.step_y = (self._grid_lines_h[self.group_rows - 1].start -
                           self._grid_lines_h[0].start) / \
                          (self.group_rows - 1)
        cfg_dict = grid_json.get('config') or {}
        if self.config.default_radius:
            self.config.radius = self.config.default_radius
        elif cfg_dict.get('radius'):
            self.config.radius = int(cfg_dict['radius'])
        elif grid_json.get('radius'):
            self.config.radius = int(grid_json['radius'])
        elif self.step_x:
            self.config.radius = int(self.step_x / 3)
        elif self.step_y:
            self.config.radius = int(self.step_y / 3)

    @property
    def img_target(self):
        if self._img_target_3ch is None:
            self._img_target_3ch = numpy.zeros(self.img_original.shape, numpy.uint8)
            self._img_target_3ch[:, :, 2] = self.img_target_mask
        return self._img_target_3ch

    @property
    def img_grid(self):
        if self._img_grid is None:
            self._img_grid = numpy.zeros(self.img_original.shape, numpy.uint8)
        return self._img_grid

    @property
    def img_peephole(self):
        if self._img_peephole is None:
            self._img_peephole = numpy.zeros(self.img_original.shape, numpy.uint8)
        return self._img_peephole

    @property
    def img_data_cache(self):
        if self._img_data_cache is None:
            self._img_data_cache = numpy.zeros(self.img_original.shape, numpy.uint8)
        return self._img_data_cache

    @property
    def nor_errors(self):
        if not self.config.nor_mask_mode or self.nor_error_mask.size == 0:
            return set()
        ys, xs = numpy.nonzero(self.nor_error_mask)
        return {BitXY(int(x), int(y)) for x, y in zip(xs.tolist(), ys.tolist())}

    def _invalidate_geometry(self):
        self._geom_cache = None
        self.geom_version += 1
        self.grid_dirty = True
        self.data_dirty = True

    def _mark_data_changed(self):
        self.data_version += 1
        self.data_dirty = True
        self.grid_dirty = True

    def get_data_array(self):
        return self.__data

    def get_grid_geometry(self):
        if self._geom_cache is not None:
            return self._geom_cache

        Vs = numpy.array([l.start for l in self._grid_lines_v], dtype=numpy.float64)
        Ve = numpy.array([l.end for l in self._grid_lines_v], dtype=numpy.float64)
        Hs = numpy.array([l.start for l in self._grid_lines_h], dtype=numpy.float64)
        He = numpy.array([l.end for l in self._grid_lines_h], dtype=numpy.float64)

        H, W = self.img_height, self.img_width

        if len(Vs) > 0 and len(Hs) > 0:
            dv = ((Ve - Vs) / H).reshape(1, -1) if H > 0 else numpy.zeros((1, len(Vs)))
            dh = ((He - Hs) / W).reshape(-1, 1) if W > 0 else numpy.zeros((len(Hs), 1))
            Vs_2d = Vs.reshape(1, -1)
            Hs_2d = Hs.reshape(-1, 1)
            denom = 1.0 - dv * dh
            denom[numpy.abs(denom) < 1e-9] = 1.0
            gx = (Vs_2d + dv * Hs_2d) / denom
            gy = Hs_2d + dh * gx
            mg_x = gx.astype(numpy.int32)
            mg_y = gy.astype(numpy.int32)
        else:
            mg_x = numpy.zeros((len(Hs), len(Vs)), dtype=numpy.int32)
            mg_y = numpy.zeros((len(Hs), len(Vs)), dtype=numpy.int32)

        self._geom_cache = {
            'mg_x': mg_x,
            'mg_y': mg_y,
            'v_starts': Vs,
            'v_ends': Ve,
            'v_min': numpy.minimum(Vs, Ve),
            'v_max': numpy.maximum(Vs, Ve),
            'h_starts': Hs,
            'h_ends': He,
            'h_min': numpy.minimum(Hs, He),
            'h_max': numpy.maximum(Hs, He),
        }
        return self._geom_cache

    def get_packed_bytes(self):
        H_bits, W_bits = self.__data.shape
        gcols = self.group_cols
        if gcols < 8 or W_bits < gcols or H_bits == 0:
            empty_bytes = numpy.zeros((H_bits, 0), dtype=numpy.uint8)
            empty_cols = numpy.zeros(0, dtype=numpy.int32)
            return empty_bytes, empty_cols

        key = (self.data_version, bool(self.config.inverted), bool(self.config.LSB_Mode), gcols, W_bits, H_bits)
        if self._packed_cache_key == key and self._packed_cache_val is not None:
            return self._packed_cache_val

        n_groups = W_bits // gcols
        bytes_per_group = gcols // 8
        used_bits_per_group = bytes_per_group * 8

        grouped = self.__data[:, :n_groups * gcols].reshape(H_bits, n_groups, gcols)
        grouped_bytes = grouped[:, :, :used_bits_per_group].reshape(H_bits, n_groups * bytes_per_group, 8)
        if self.config.inverted:
            grouped_bytes = ~grouped_bytes

        bitorder = 'little' if self.config.LSB_Mode else 'big'
        packed = numpy.packbits(grouped_bytes, axis=2, bitorder=bitorder).squeeze(axis=2)

        group_bases = (numpy.arange(n_groups, dtype=numpy.int32) * gcols)[:, None]
        byte_offsets = (numpy.arange(bytes_per_group, dtype=numpy.int32) * 8)[None, :]
        byte_bit_x = (group_bases + byte_offsets).ravel()

        self._packed_cache_key = key
        self._packed_cache_val = (packed, byte_bit_x)
        return self._packed_cache_val

    def get_bit_dirty_rect(self, bit_xy):
        bx, by = bit_xy
        if not (0 <= bx < self.bit_width and 0 <= by < self.bit_height):
            return None
        geom = self.get_grid_geometry()
        cx = int(geom['mg_x'][by, bx])
        cy = int(geom['mg_y'][by, bx])
        pad = int(self.config.radius) + max(0, int(self.config.dilate)) + 8
        x0, y0 = cx - pad, cy - pad
        x1, y1 = cx + pad, cy + pad

        if self.config.img_display_data and self.group_cols >= 8:
            gcols = self.group_cols
            group_idx = bx // gcols
            in_group = bx % gcols
            byte_idx = in_group // 8
            if group_idx < (self.bit_width // gcols) and byte_idx < (gcols // 8):
                byte_bx = group_idx * gcols + byte_idx * 8
                tx = int(geom['mg_x'][by, byte_bx])
                ty = int(geom['mg_y'][by, byte_bx])
                char_px = max(12, int(26 * self.config.font_size))
                n_chars = 8 if self.config.img_display_binary else 2
                x0 = min(x0, tx - 4)
                y0 = min(y0, ty - char_px - 6)
                x1 = max(x1, tx + char_px * n_chars + 12)
                y1 = max(y1, ty + 10)
        return (x0, y0, x1 - x0, y1 - y0)

    def shift_xy(self, dx, dy):
        """Move data points a relative amount relative to existing image. Used to align an old project to a new image"""
        for line in self._grid_lines_v:
             line.start += dx
             line.end += dx
        for line in self._grid_lines_h:
             line.start += dy
             line.end += dy
        self._invalidate_geometry()
        if self.config.nor_mask_mode:
             self.update_nor_errors()

    def __parse_grid_bit_data(self, data):
        if isinstance(data, list):
            try:
                data = "".join(data)
            except Exception:
                print("File 'data' field is in unknown format. Ignoring.")
                return False
        if not isinstance(data, str):
            print("File 'data' field is incompatible type '%s'. Ignoring." % str(type(data)))
            return False
        expected_len = self.bit_height * self.bit_width
        if expected_len != len(data):
            print("Data length (%d) is different than the number of "
                  "grid intersections (%d). Ignoring data" %
                  (len(data), expected_len))
            return False
        raw = numpy.frombuffer(data.encode('latin1'), dtype=numpy.uint8)
        valid_mask = (raw == ord('0')) | (raw == ord('1'))
        if not numpy.all(valid_mask):
            bad_chars = set(data).difference({'0', '1'})
            print("File 'data' contains not 0/1 characters: %s." % bad_chars)
            return False

        # JSON data is stored column-major (outer bit_x, inner bit_y)
        if expected_len > 0:
            self.__data = (raw == ord('1')).reshape((self.bit_width, self.bit_height)).T.copy()
        self._mark_data_changed()
        return True

    def _calculate_grid_intersections(self):
        geom = self.get_grid_geometry()
        return geom['mg_x'], geom['mg_y']

    def redraw_grid(self, viewport=None, fast=False):
        if not self.grid_dirty and viewport is None:
            return
        
        # Clear viewport area if provided, else clear whole image
        if viewport:
             vx, vy, vw, vh = viewport
             vx = max(0, int(vx))
             vy = max(0, int(vy))
             vw = min(self.img_width - vx, int(vw))
             vh = min(self.img_height - vy, int(vh))
             self.img_grid[vy:vy+vh, vx:vx+vw] = 0
             if self.config.img_display_peephole:
                 self.img_peephole[vy:vy+vh, vx:vx+vw] = 0
        else:
             self.img_grid.fill(0)
             if self.config.img_display_peephole:
                 self.img_peephole.fill(0)

        t = time.time()
        
        # Draw skewed lines
        # Optimization: Culling. Check if line intersects viewport?
        # Vertical line: check x at top and bottom. If both outside range left or right, skip.
        # Conservatively: min(start, end) > vx+vw OR max(start, end) < vx -> Skip
        
        for i, l in enumerate(self._grid_lines_v):
             # Culling
             if viewport:
                  min_x, max_x = min(l.start, l.end), max(l.start, l.end)
                  if min_x > vx + vw or max_x < vx: continue
             
             is_selected = (self.mode_is_grid() and i in self.selected_indices_v)
             color = RED if is_selected else BLUE
             cv.line(self.img_grid, (int(l.start), 0), (int(l.end), self.img_height), color, 1)
             
             if self.mode_is_grid():
                  h_rad = 4 if is_selected else 2
                  h_col = GREEN if is_selected else YELLOW
                  
                  # Start Handle
                  rad_s = h_rad
                  col_s = h_col
                  if is_selected and self.selected_handle in ('start', 'both'):
                       rad_s = 6
                       col_s = CYAN
                  cv.circle(self.img_grid, (int(l.start), 0), rad_s, col_s, -1)
                  
                  # End Handle
                  rad_e = h_rad
                  col_e = h_col
                  if is_selected and self.selected_handle in ('end', 'both'):
                       rad_e = 6
                       col_e = CYAN
                  cv.circle(self.img_grid, (int(l.end), self.img_height), rad_e, col_e, -1)

                  # Mid Handle only if selected
                  if is_selected and self.selected_handle == 'both':
                       my = self.img_height // 2
                       mx = int(l.get_at(my, self.img_height))
                       cv.rectangle(self.img_grid, (mx-4, my-4), (mx+4, my+4), GREEN, -1)

        for i, l in enumerate(self._grid_lines_h):
             # Culling
             if viewport:
                  # Skewed H-lines: y varies.
                  min_y, max_y = min(l.start, l.end), max(l.start, l.end)
                  if min_y > vy + vh or max_y < vy: continue

             is_selected = (self.mode_is_grid() and i in self.selected_indices_h)
             color = RED if is_selected else BLUE
             
             try:
                 y1, y2 = int(l.start), int(l.end)
                 y1 = max(-20000, min(20000, y1))
                 y2 = max(-20000, min(20000, y2))
                 cv.line(self.img_grid, (0, y1), (self.img_width, y2), color, 1)

                 if self.mode_is_grid():
                      h_rad = 4 if is_selected else 2
                      h_col = GREEN if is_selected else YELLOW
                      # Start Handle
                      rad_s = h_rad
                      col_s = h_col
                      if is_selected and self.selected_handle in ('start', 'both'):
                           rad_s = 6
                           col_s = CYAN
                      cv.circle(self.img_grid, (0, y1), rad_s, col_s, -1)
                      # End Handle
                      rad_e = h_rad
                      col_e = h_col
                      if is_selected and self.selected_handle in ('end', 'both'):
                           rad_e = 6
                           col_e = CYAN
                      cv.circle(self.img_grid, (self.img_width, y2), rad_e, col_e, -1)

                      # Mid Handle
                      if is_selected and self.selected_handle == 'both':
                           mx = self.img_width // 2
                           my = int(l.get_at(mx, self.img_width))
                           my = max(-20000, min(20000, my))
                           cv.rectangle(self.img_grid, (mx-4, my-4), (mx+4, my+4), GREEN, -1)
             except (ValueError, OverflowError):
                 pass

        t = time.time()
        
        if fast:
            self.grid_dirty = False
            return

        # Calculate intersection points
        mg_x, mg_y = self._calculate_grid_intersections()
        
        if mg_x.size == 0:
            self.grid_dirty = False
            return
            
        h, w = self.img_shape[:2]
        grid_x_safe = numpy.clip(mg_x, 0, w-1)
        grid_y_safe = numpy.clip(mg_y, 0, h-1)
        
        # mg_x, mg_y are already meshgrid-like (Nr, Nc)
        # Proceed with existing mask logic using these points
        
        # 2. State masks (Grid based)
        # Retrieve logical state from __data
        # data_state matches grid dimensions (H_grid, W_grid)
        data_state = self.__data.copy()
        if self.config.inverted:
            data_state = ~data_state
        
        # Viewport Culling Mask
        if viewport:
            # Select points roughly within viewport
            # mg_x, mg_y are (H_grid, W_grid)
            vx, vy, vw, vh = viewport
            # Add margin for radius
            margin = int(self.config.radius) + 5
            vx, vy = vx - margin, vy - margin
            vw, vh = vw + 2*margin, vh + 2*margin
            
            # Create boolean mask
            viewport_mask = (mg_x >= vx) & (mg_x < vx+vw) & \
                            (mg_y >= vy) & (mg_y < vy+vh)
                            
            # Apply to data_state?
            # Wait, data_state controls Blue/Green.
            # If we mask data_state, the False values become True? No.
            # If we mask, we want to set EVERYTHING to False outside viewport.
            # But grid_blue is ~data_state. So outside becomes True?
            
            # Better strategy: Apply viewport_mask to final grid_blue/green masks.
        else:
            viewport_mask = None
        
        # Initial assignment
        grid_green = data_state
        grid_blue = ~data_state
        
        # Determine Edit/Select Logic
        grid_white = None
        grid_red = None
        
        if self.Edit_x >= 0:
            # Create a bool mask for the grid
            grid_select_mask = numpy.zeros(data_state.shape, dtype=bool)
            
            # Use broadcasting or ranges to set True
            H_grid, W_grid = data_state.shape
            
            # bit_xy.x == self.Edit_x
            if 0 <= self.Edit_x < W_grid:
                grid_select_mask[:, self.Edit_x] = True
            
            # bit_xy.y == self.Edit_y and range
            if 0 <= self.Edit_y < H_grid:
                sx = self.Edit_x - (self.Edit_x % self.group_cols)
                start_x = max(0, sx)
                end_x = min(W_grid, sx + self.group_cols)
                grid_select_mask[self.Edit_y, start_x:end_x] = True
                
            # Filter selected from Blue/Green
            # grid_select_mask indicates "Edit/Selected"
            
            # Extract Selected Blue/Green to become Red/White
            # If was Green (ON) and Selected -> White
            grid_white = grid_green & grid_select_mask
            # If was Blue (OFF) and Selected -> Red
            grid_red = grid_blue & grid_select_mask
            
            # Remove Selected from Blue/Green
            grid_green = grid_green & ~grid_select_mask
            grid_blue = grid_blue & ~grid_select_mask
        
        # Apply Viewport Culling if active
        if viewport_mask is not None:
             grid_blue &= viewport_mask
             grid_green &= viewport_mask
             if grid_white is not None: grid_white &= viewport_mask
             if grid_red is not None: grid_red &= viewport_mask
        else:
             viewport_mask = numpy.ones(mg_x.shape, dtype=bool)

        if self.config.img_display_peephole:
            all_x = mg_x[viewport_mask].ravel().tolist()
            all_y = mg_y[viewport_mask].ravel().tolist()
            pr = int(self.config.radius) + 1
            for x, y in zip(all_x, all_y):
                cv.circle(self.img_peephole, (x, y), pr, WHITE, -1)

        rad = int(self.config.radius)
        thick = 2
        dilate_val = self.config.dilate
        erode_val = int(self.config.erode)

        def draw_subset(xs, ys, color, radius, thickness, img, dilate=0, erode=0):
            for x, y in zip(xs, ys):
                cv.circle(img, (x, y), radius, color, thickness)
                if dilate > 0:
                     cv.circle(img, (x, y), radius + dilate, color, 1)
                if erode > 0:
                     cv.circle(img, (x, y), max(1, radius - erode), color, 1)

        futures = []
        low_mask = None
        if self.config.show_low_confidence and self.low_conf_mask.shape == data_state.shape and numpy.any(self.low_conf_mask):
             low_mask = self.low_conf_mask & viewport_mask
             if grid_blue is not None: grid_blue &= ~low_mask
             if grid_green is not None: grid_green &= ~low_mask
             if grid_red is not None: grid_red &= ~low_mask
             if grid_white is not None: grid_white &= ~low_mask

        err_mask = None
        if self.config.nor_mask_mode and self.nor_error_mask.shape == data_state.shape and numpy.any(self.nor_error_mask):
             err_mask = self.nor_error_mask & viewport_mask
             if grid_blue is not None: grid_blue &= ~err_mask
             if grid_green is not None: grid_green &= ~err_mask
             if grid_red is not None: grid_red &= ~err_mask
             if grid_white is not None: grid_white &= ~err_mask
             if low_mask is not None: low_mask &= ~err_mask

        layers = [(grid_blue, BLUE), (grid_green, GREEN), (grid_red, RED), (grid_white, WHITE)]
        if low_mask is not None:
             layers.append((low_mask, ORANGE))
        if err_mask is not None:
             layers.append((err_mask, CYAN))

        for grid_mask, color in layers:
            if grid_mask is None or not numpy.any(grid_mask):
                continue

            xs = mg_x[grid_mask].ravel()
            ys = mg_y[grid_mask].ravel()
            n_points = len(xs)
            if n_points == 0:
                continue

            n_chunks = self.config.threads if n_points >= 100000 else 1
            chunk_size = (n_points + n_chunks - 1) // n_chunks

            if n_chunks == 1:
                 draw_subset(xs.tolist(), ys.tolist(), color, rad, thick, self.img_grid, dilate_val, erode_val)
            else:
                if self.executor is None:
                    self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.config.threads)
                for i in range(0, n_points, chunk_size):
                    end = min(i + chunk_size, n_points)
                    futures.append(self.executor.submit(
                        draw_subset, xs[i:end].tolist(), ys[i:end].tolist(),
                        color, rad, thick, self.img_grid, dilate_val, erode_val))

        if futures:
            concurrent.futures.wait(futures)

        self.grid_dirty = False

    def render_image(self, img_display=None, rgb=False, viewport=None, fast=False):
        t = time.time()
        if img_display is None:
             img_display = numpy.zeros(self.img_original.shape, numpy.uint8)
        if self.config.img_display_blank_image:
            img_display.fill(0)
        elif self.config.img_display_original:
            numpy.copyto(img_display, self.img_original)
        else:
            numpy.copyto(img_display, self.img_target)

        if self.config.img_display_grid:
            self.redraw_grid(viewport=viewport, fast=fast)
            cv.bitwise_or(img_display, self.img_grid, img_display)
        elif self.config.img_display_peephole:
            self.img_peephole.fill(0)
            mg_x, mg_y = self._calculate_grid_intersections()
            pr = int(self.config.radius) + 1
            for x, y in zip(mg_x.ravel().tolist(), mg_y.ravel().tolist()):
                cv.circle(self.img_peephole, (x, y), pr, WHITE, -1)

        if self.config.img_display_peephole:
            cv.bitwise_and(img_display, self.img_peephole, img_display)

        if self.config.img_display_data:
            self.render_data_layer(img_display)

        if self.annotate:
            self.render_annotate(img_display)
            
        print("render_image time:", time.time()-t)

        if rgb:
            cv.cvtColor(img_display, cv.COLOR_BGR2RGB, img_display);

        return img_display

    def _sample_box_sums(self, xs, ys, delta):
        H, W = self.img_height, self.img_width
        integ = self._target_integral
        if delta < 1:
            x0 = numpy.clip(xs, 0, W)
            x1 = numpy.clip(xs + 1, 0, W)
            y0 = numpy.clip(ys, 0, H)
            y1 = numpy.clip(ys + 1, 0, H)
        else:
            x0 = numpy.clip(xs - delta, 0, W)
            x1 = numpy.clip(xs + delta, 0, W)
            y0 = numpy.clip(ys - delta, 0, H)
            y1 = numpy.clip(ys + delta, 0, H)
        counts = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
        return counts.astype(numpy.int64) * 255

    def _get_tophat_integral(self):
        r_bucket = max(2, int(round(self.config.radius)) if self.config.radius else 4)
        if self._tophat_integral is None or self._tophat_cache_r != r_bucket:
            _, self._tophat_integral = compute_tophat_and_integral(self.img_original, r_bucket)
            self._tophat_cache_r = r_bucket
        return self._tophat_integral

    def _ensure_aux_masks(self):
        want = (self.bit_height, self.bit_width)
        if self.__data.shape != want:
            self.__data = numpy.zeros(want, dtype=bool)
        if self.nor_error_mask.shape != want:
            self.nor_error_mask = numpy.zeros(want, dtype=bool)
        if self.low_conf_mask.shape != want:
            self.low_conf_mask = numpy.zeros(want, dtype=bool)
        if self.bit_confidence.shape != want:
            self.bit_confidence = numpy.ones(want, dtype=numpy.float32)

    def refresh_confidence_scores(self):
        """Compute per-bit confidence scores without overwriting current bit values (e.g. after JSON load)."""
        self._ensure_aux_masks()
        mg_x, mg_y = self._calculate_grid_intersections()
        if mg_x.size == 0:
            return
        th_integ = self._get_tophat_integral()
        pred_bits, conf, _, _ = adaptive_classify_bits(
            th_integ, self._target_integral,
            self.img_height, self.img_width,
            mg_x, mg_y,
            max(2, self.config.radius),
            confidence_thresh=self.config.confidence_thresh,
        )
        # Flag any saved bit that contradicts the image's detected bit state as 0% confident
        disagree = (self.__data != pred_bits)
        if numpy.any(disagree):
            conf = conf.copy()
            conf[disagree] = 0.0
        self.bit_confidence[:] = conf
        self.low_conf_mask[:] = conf < float(self.config.confidence_thresh)
        self.grid_dirty = True

    def update_confidence_threshold(self):
        """Re-apply confidence_thresh to cached bit_confidence without overwriting manual bit edits."""
        self._ensure_aux_masks()
        self.low_conf_mask[:] = self.bit_confidence < float(self.config.confidence_thresh)
        self.grid_dirty = True

    def read_data(self, bit_pairs=None):
        process_redone = self.__process_target_image()
        self._ensure_aux_masks()

        mg_x, mg_y = self._calculate_grid_intersections()
        if mg_x.size == 0:
            return

        if getattr(self.config, 'adaptive_detect', True):
            th_integ = self._get_tophat_integral()
            bits, conf, low_mask, _ = adaptive_classify_bits(
                th_integ, self._target_integral,
                self.img_height, self.img_width,
                mg_x, mg_y,
                max(2, self.config.radius),
                confidence_thresh=self.config.confidence_thresh,
            )
            if bit_pairs is None:
                self.__data[:] = bits
                self.bit_confidence[:] = conf
                self.low_conf_mask[:] = low_mask
                self._mark_data_changed()
                if self.config.nor_mask_mode:
                    self.update_nor_errors()
                return

            pairs = list(bit_pairs)
            if not pairs:
                return
            arr = numpy.asarray(pairs, dtype=numpy.int32)
            bxs, bys = arr[:, 0], arr[:, 1]
            valid = (bxs >= 0) & (bxs < self.bit_width) & (bys >= 0) & (bys < self.bit_height)
            bxs, bys = bxs[valid], bys[valid]
            if bxs.size == 0:
                return

            self.__data[bys, bxs] = bits[bys, bxs]
            self.bit_confidence[bys, bxs] = conf[bys, bxs]
            self.low_conf_mask[bys, bxs] = low_mask[bys, bxs]
            self._mark_data_changed()
            if self.config.nor_mask_mode:
                self.update_nor_errors((bxs, bys))
            return

        maxval = max(1.0, (self.config.radius ** 2) * 255.0)
        thresh = maxval / max(1, self.config.bit_thresh_div)
        delta = int(self.config.radius // 2)
        denom_conf = max(1.0, thresh)

        if process_redone or bit_pairs is None:
            values = self._sample_box_sums(mg_x, mg_y, delta)
            self.__data[:] = (values > thresh)
            conf = numpy.clip(numpy.abs(values - thresh) / denom_conf, 0.0, 1.0).astype(numpy.float32)
            self.bit_confidence[:] = conf
            self.low_conf_mask[:] = conf < float(self.config.confidence_thresh)
            self._mark_data_changed()
            if self.config.nor_mask_mode:
                self.update_nor_errors()
            return

        pairs = list(bit_pairs)
        if not pairs:
            return
        arr = numpy.asarray(pairs, dtype=numpy.int32)
        bxs = arr[:, 0]
        bys = arr[:, 1]
        valid = (bxs >= 0) & (bxs < self.bit_width) & (bys >= 0) & (bys < self.bit_height)
        bxs, bys = bxs[valid], bys[valid]
        if bxs.size == 0:
            return

        values = self._sample_box_sums(mg_x[bys, bxs], mg_y[bys, bxs], delta)
        self.__data[bys, bxs] = (values > thresh)
        conf = numpy.clip(numpy.abs(values - thresh) / denom_conf, 0.0, 1.0).astype(numpy.float32)
        self.bit_confidence[bys, bxs] = conf
        self.low_conf_mask[bys, bxs] = conf < float(self.config.confidence_thresh)
        self._mark_data_changed()

        if self.config.nor_mask_mode:
            self.update_nor_errors((bxs, bys))

    def get_region_sum(self, img_xy, radius):
        delta = max(1, int(radius // 2))
        x, y = int(img_xy[0]), int(img_xy[1])
        H, W = self.img_height, self.img_width
        x0 = max(0, min(W, x - delta))
        y0 = max(0, min(H, y - delta))
        x1 = max(0, min(W, x + delta))
        y1 = max(0, min(H, y + delta))
        if x0 >= x1 or y0 >= y1:
            return 0
        integ = self._target_integral
        count = int(integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0])
        return count * 255

    def check_nor_error(self, bit_xy):
        if not self.config.nor_mask_mode:
             return
        bx, by = bit_xy
        if not (0 <= bx < self.bit_width and 0 <= by < self.bit_height):
             return
        if self.nor_error_mask.shape != self.__data.shape:
             self.nor_error_mask = numpy.zeros(self.__data.shape, dtype=bool)

        primary_val = bool(self.__data[by, bx])
        img_xy = self.bitxy_to_imgxy(bit_xy)
        offset = int(self.config.radius * self.config.nor_offset_factor)
        sec_xy = (img_xy.x + offset, img_xy.y)

        sec_radius = self.config.radius * self.config.nor_radius_factor
        delta = max(1, int(sec_radius // 2))
        val_sum = self.get_region_sum(sec_xy, sec_radius)
        thresh = ((2 * delta) * (2 * delta) * 255) / self.config.bit_thresh_div
        sec_val = val_sum > thresh
        self.nor_error_mask[by, bx] = (primary_val == sec_val)

    def update_nor_errors(self, bit_pairs=None):
        if self.nor_error_mask.shape != self.__data.shape:
             self.nor_error_mask = numpy.zeros(self.__data.shape, dtype=bool)

        if not self.config.nor_mask_mode:
             self.nor_error_mask.fill(False)
             self.grid_dirty = True
             return

        mg_x, mg_y = self._calculate_grid_intersections()
        if mg_x.size == 0:
             self.nor_error_mask.fill(False)
             return

        offset = int(self.config.radius * self.config.nor_offset_factor)
        sec_radius = self.config.radius * self.config.nor_radius_factor
        delta = max(1, int(sec_radius // 2))
        thresh = ((2 * delta) * (2 * delta) * 255) / self.config.bit_thresh_div

        if bit_pairs is None:
             val_sum = self._sample_box_sums(mg_x + offset, mg_y, delta)
             sec_val = val_sum > thresh
             self.nor_error_mask[:] = (self.__data == sec_val)
             self.grid_dirty = True
             return

        if isinstance(bit_pairs, tuple) and len(bit_pairs) == 2 and isinstance(bit_pairs[0], numpy.ndarray):
             bxs, bys = bit_pairs
        else:
             pairs = list(bit_pairs)
             if not pairs:
                  return
             arr = numpy.asarray(pairs, dtype=numpy.int32)
             bxs, bys = arr[:, 0], arr[:, 1]
             valid = (bxs >= 0) & (bxs < self.bit_width) & (bys >= 0) & (bys < self.bit_height)
             bxs, bys = bxs[valid], bys[valid]
        if bxs.size == 0:
             return

        val_sum = self._sample_box_sums(mg_x[bys, bxs] + offset, mg_y[bys, bxs], delta)
        sec_val = val_sum > thresh
        self.nor_error_mask[bys, bxs] = (self.__data[bys, bxs] == sec_val)
        self.grid_dirty = True

    def get_pixel(self, img_xy):
        img_x, img_y = img_xy
        return int(self.img_target_mask[img_y, img_x])

    def write_data_as_txt(self, f):
        for bit_y in range(self.bit_height):
            if bit_y and bit_y % self.group_rows == 0:
                f.write('\n') # Put a space between row gaps
            for bit_x in range(self.bit_width):
                if bit_x and bit_x % self.group_cols == 0:
                    f.write(' ')
                bit = self.get_data(BitXY(bit_x, bit_y)) ^ self.config.inverted
                f.write("1" if bit else "0")
            f.write('\n') # Newline afer every row

    def load_txt_data(self, f):
        content = f.read()
        raw = numpy.frombuffer(content.encode('latin1'), dtype=numpy.uint8)
        bits = raw[(raw == ord('0')) | (raw == ord('1'))]
        assert len(bits) == self.bit_n, "Wanted %u bits (%uw x %uh) but got %u bits" % (
                self.bit_n, self.bit_width, self.bit_height, len(bits))

        if self.bit_n > 0:
            self.__data = (bits == ord('1')).reshape((self.bit_height, self.bit_width)).copy()
        self._mark_data_changed()
        if self.config.nor_mask_mode:
            self.update_nor_errors()

    def dump_grid_configuration(self, grid_dir_path):
        config = dict(self.config.__dict__)
        config['view'] = config['view'].__dict__

        # Store the img path relative to the grid file
        img_fn_rel = os.path.relpath(str(self.img_fn), str(grid_dir_path))

        # Column-major ("1"/"0" with outer bit_x, inner bit_y)
        col_major_bits = numpy.where(self.__data.T.ravel(), '1', '0').tolist()
        j = {
            'version': (1, 1),
            'data': col_major_bits,
            'grid_points_x': [l.to_json() for l in self._grid_lines_v],
            'grid_points_y': [l.to_json() for l in self._grid_lines_h],
            'fn': config,
            'group_cols': self.group_cols,
            'group_rows': self.group_rows,
            'config': config,
            'img_fn': img_fn_rel,
            }
        return j

    def __process_target_image(self):
        new_cache_value = (self.config.pix_thresh_min,
                           self.config.dilate, self.config.erode)
        if self.__process_cache == new_cache_value:
            return False
        self.__process_cache = new_cache_value

        t = time.time()
        # Threshold only the Red channel (equivalent to BGR threshold & (0, 0, 255), 3x faster & 1/3 RAM)
        _, mask = cv.threshold(self.img_original[:, :, 2], self.config.pix_thresh_min,
                               0xff, cv.THRESH_BINARY)
        if self.config.dilate > 0:
            mask = cv.dilate(mask, None, iterations=int(self.config.dilate))
        if self.config.erode > 0.0:
            mask = cv.erode(mask, None, iterations=int(self.config.erode))

        self.img_target_mask = mask
        self._img_target_3ch = None
        self._target_integral = cv.integral((mask >> 7), sdepth=cv.CV_32S)
        self.target_version += 1

        print("process_image time", time.time() - t)
        return True

    def _get_intersection(self, v_idx, h_idx):
        if not (0 <= v_idx < len(self._grid_lines_v)) or \
           not (0 <= h_idx < len(self._grid_lines_h)):
             return (0, 0)
        if self._geom_cache is not None:
             mg_x = self._geom_cache['mg_x']
             mg_y = self._geom_cache['mg_y']
             return int(mg_x[h_idx, v_idx]), int(mg_y[h_idx, v_idx])

        v = self._grid_lines_v[v_idx]
        h = self._grid_lines_h[h_idx]
        H, W = self.img_height, self.img_width
        dv = (v.end - v.start) / H if H else 0
        dh = (h.end - h.start) / W if W else 0
        denom = 1.0 - dv * dh
        if abs(denom) < 1e-9:
             denom = 1.0
        x = (v.start + dv * h.start) / denom
        y = h.start + dh * x
        return int(x), int(y)

    def bitx_to_imgx(self, bit_x):
        if not (0 <= bit_x < self.bit_width):
            raise IndexError("Bit x-coordinate (%d) out of range" % bit_x)
        return int(self._grid_lines_v[bit_x].start)

    def bity_to_imgy(self, bit_y):
        if not (0 <= bit_y < self.bit_height):
            raise IndexError("Bit y-coordinate (%d) out of range" % bit_y)
        return int(self._grid_lines_h[bit_y].start)

    def bitxy_to_imgxy(self, bit_xy):
        bit_x, bit_y = bit_xy
        if not (0 <= bit_x < self.bit_width) or not (0 <= bit_y < self.bit_height):
            raise IndexError("Bit coordinate (%d, %d) out of range" % bit_xy)
        x, y = self._get_intersection(bit_x, bit_y)
        return ImgXY(x, y)

    def imgxy_to_bitxy(self, img_xy, autocenter=True):
        img_x, img_y = img_xy
        if not (0 <= img_x < self.img_width) or not (0 <= img_y < self.img_height):
            raise IndexError("Image coordinate (%d, %d) out of range" % img_xy)

        geom = self.get_grid_geometry()
        Vs, Ve = geom['v_starts'], geom['v_ends']
        Hs, He = geom['h_starts'], geom['h_ends']
        if Vs.size == 0 or Hs.size == 0:
            raise IndexError("No grid lines defined")

        H, W = self.img_height, self.img_width
        lx = Vs + (Ve - Vs) * (img_y / H) if H else Vs
        ly = Hs + (He - Hs) * (img_x / W) if W else Hs

        if autocenter:
            delta = max(self.config.radius / 2.0, 5.0)
            hits_x = numpy.flatnonzero(numpy.abs(lx - img_x) <= delta)
            if hits_x.size == 0:
                raise IndexError("No bit near image coordinate (%d, %d)" % img_xy)
            hits_y = numpy.flatnonzero(numpy.abs(ly - img_y) <= delta)
            if hits_y.size == 0:
                raise IndexError("No bit near image coordinate (%d, %d)" % img_xy)
            # Pick closest line among hits (or first hit)
            best_x = int(hits_x[numpy.argmin(numpy.abs(lx[hits_x] - img_x))])
            best_y = int(hits_y[numpy.argmin(numpy.abs(ly[hits_y] - img_y))])
            return BitXY(best_x, best_y)
        else:
            best_x = int(numpy.argmin(numpy.abs(lx - img_x)))
            best_y = int(numpy.argmin(numpy.abs(ly - img_y)))
            return BitXY(best_x, best_y)

    def get_data(self, bit_xy, inv=False):
        bit_x, bit_y = bit_xy
        ret = bool(self.__data[bit_y, bit_x])
        return (not ret) if inv else ret

    def set_data(self, bit_xy, val, clear_low_conf=True):
        bit_x, bit_y = bit_xy
        self.__data[bit_y, bit_x] = bool(val)
        if clear_low_conf and 0 <= bit_y < self.low_conf_mask.shape[0] and 0 <= bit_x < self.low_conf_mask.shape[1]:
            self.low_conf_mask[bit_y, bit_x] = False
            self.bit_confidence[bit_y, bit_x] = 1.0
        self._mark_data_changed()
        if self.config.nor_mask_mode:
             self.check_nor_error(bit_xy)
        return bool(val)

    def toggle_data(self, bit_xy):
        bx, by = bit_xy
        old_val = self.get_data(bit_xy)
        old_lc = bool(self.low_conf_mask[by, bx]) if (0 <= by < self.low_conf_mask.shape[0] and 0 <= bx < self.low_conf_mask.shape[1]) else False
        old_cf = float(self.bit_confidence[by, bx]) if (0 <= by < self.bit_confidence.shape[0] and 0 <= bx < self.bit_confidence.shape[1]) else 1.0
        self.history.push(ToggleBitCommand(self, bit_xy, old_val, old_low_conf=old_lc, old_conf=old_cf))
        return self.set_data(bit_xy, not old_val, clear_low_conf=True)

    def confirm_bit(self, bit_xy):
        """Mark a low-confidence bit as reviewed/confirmed without changing its 0/1 state."""
        bx, by = bit_xy
        if 0 <= by < self.low_conf_mask.shape[0] and 0 <= bx < self.low_conf_mask.shape[1]:
            self.low_conf_mask[by, bx] = False
            self.bit_confidence[by, bx] = 1.0
            self.grid_dirty = True
            return True
        return False

    def get_low_confidence_bits(self):
        """Return list of BitXY(x, y) sorted in reading order (row-major) where low_conf_mask is True."""
        if self.low_conf_mask.size == 0 or not numpy.any(self.low_conf_mask):
            return []
        ys, xs = numpy.nonzero(self.low_conf_mask)
        return [BitXY(int(x), int(y)) for y, x in zip(ys.tolist(), xs.tolist())]

    def _capture_grid_snapshot(self):
        return {
            "v_lines": [(l.start, l.end) for l in self._grid_lines_v],
            "h_lines": [(l.start, l.end) for l in self._grid_lines_h],
            "data": self.__data.copy(),
            "nor_error_mask": self.nor_error_mask.copy(),
            "low_conf_mask": self.low_conf_mask.copy(),
            "bit_confidence": self.bit_confidence.copy(),
            "radius": self.config.radius,
            "step_x": self.step_x,
            "step_y": self.step_y,
            "group_cols": self.group_cols,
            "group_rows": self.group_rows,
        }

    def _apply_grid_snapshot(self, snap):
        self._grid_lines_v = [GridLine(s, e) for s, e in snap["v_lines"]]
        self._grid_lines_h = [GridLine(s, e) for s, e in snap["h_lines"]]
        self.__data = snap["data"].copy()
        self.nor_error_mask = snap["nor_error_mask"].copy()
        self.low_conf_mask = snap["low_conf_mask"].copy()
        self.bit_confidence = snap["bit_confidence"].copy()
        self.config.radius = snap["radius"]
        self.step_x = snap["step_x"]
        self.step_y = snap["step_y"]
        if "group_cols" in snap:
            self.group_cols = snap["group_cols"]
        if "group_rows" in snap:
            self.group_rows = snap["group_rows"]
        self.selected_indices_v.clear()
        self.selected_indices_h.clear()
        self.selected_line_v = None
        self.selected_line_h = None
        self._invalidate_geometry()
        self._mark_data_changed()

    def auto_detect_grid(self, roi=None, filter_rails=True, push_history=True):
        """
        Automatically detect all horizontal and vertical ROM bit lines (full image or ROI),
        enforcing uniform spacing within each group of ``self.group_cols`` / ``self.group_rows``
        while jumping across inter-group rails/vias, set optimal bit radius, read all bits
        adaptively, and push an undoable command.
        Returns (num_cols, num_rows, num_low_conf).
        """
        old_snap = self._capture_grid_snapshot()
        res = auto_detect_rom_grid(
            self.img_original,
            roi=roi,
            hint_radius=0,
            filter_rails=filter_rails,
            group_cols=self.group_cols,
            group_rows=self.group_rows,
        )
        v_lines = res["v_lines"]
        h_lines = res["h_lines"]
        if not v_lines or not h_lines:
            return (0, 0, 0)

        self._grid_lines_v = [GridLine(s, e) for s, e in v_lines]
        self._grid_lines_h = [GridLine(s, e) for s, e in h_lines]
        self.config.radius = int(res["recommended_radius"])
        self.step_x = float(res["pitch_x"])
        self.step_y = float(res["pitch_y"])
        self.selected_indices_v.clear()
        self.selected_indices_h.clear()
        self.selected_line_v = None
        self.selected_line_h = None

        self._invalidate_geometry()
        self.__data = numpy.zeros((self.bit_height, self.bit_width), dtype=bool)
        self.nor_error_mask = numpy.zeros((self.bit_height, self.bit_width), dtype=bool)
        self.low_conf_mask = numpy.zeros((self.bit_height, self.bit_width), dtype=bool)
        self.bit_confidence = numpy.ones((self.bit_height, self.bit_width), dtype=numpy.float32)
        self.read_data()

        if push_history:
            self.history.push(SetGridCommand(self, old_snap, self._capture_grid_snapshot()))

        return (self.bit_width, self.bit_height, int(numpy.count_nonzero(self.low_conf_mask)))

    def update_radius(self):
        if self.config.radius:
            return

        if self.config.default_radius:
            self.config.radius = self.config.default_radius
            self.grid_dirty = True
        else:
            if self.step_x:
                self.config.radius = int(self.step_x / 3)
                self.grid_dirty = True
            elif self.step_y:
                self.config.radius = int(self.step_y / 3)
                self.grid_dirty = True

    def auto_center(self, img_xy):
        '''
        Auto center image global x/y coordinate on contiguous pixel x/y runs
        '''
        img_x, img_y = img_xy
        x_min = img_x
        while self.get_pixel((img_y, x_min)) != 0.0:
            x_min -= 1
        x_max = img_x
        while self.get_pixel((img_y, x_max)) != 0.0:
            x_max += 1
        img_x = x_min + ((x_max - x_min) // 2)
        y_min = img_y
        while self.get_pixel((y_min, img_x)) != 0.0:
            y_min -= 1
        y_max = img_y
        while self.get_pixel((y_max, img_x)) != 0.0:
            y_max += 1
        img_y = y_min + ((y_max - y_min) // 2)
        return ImgXY(img_x, img_y)

    #def draw_Hline(self, img_y, intersections):
    #    cv.line(self.img_grid, (0, img_y), (self.img_width, img_y), BLUE, 1)
    #    for gridx in self._grid_points_x:
    #        self.grid_draw_circle((gridx, img_y), BLUE)
    #
    #def draw_Vline(self, img_x, intersections):
    #    cv.line(self.img_grid, (img_x, 0), (img_x, self.img_height), BLUE, 1)
    #    for gridy in self._grid_points_y:
    #        self.grid_draw_circle((img_x, gridy), BLUE)

    def grid_draw_circle(self, img_xy, color, thick=1):
        cv.circle(self.img_grid, img_xy, int(self.config.radius), BLACK, -1)
        cv.circle(self.img_grid, img_xy, int(self.config.radius), color, thick)

    def render_data_layer(self, img):
        if self.data_dirty:
            self.img_data_cache.fill(0)
            packed, byte_bit_x = self.get_packed_bytes()
            if packed.size > 0:
                mg_x, mg_y = self._calculate_grid_intersections()
                lut = _BIN_LUT if self.config.img_display_binary else _HEX_LUT
                search_set = set(self.Search_HEX) if self.Search_HEX else None
                font_size = self.config.font_size
                for bit_y in range(packed.shape[0]):
                    row_vals = packed[bit_y]
                    row_x = mg_x[bit_y, byte_bit_x]
                    row_y = mg_y[bit_y, byte_bit_x]
                    for j in range(packed.shape[1]):
                        num = int(row_vals[j])
                        textcolor = YELLOW if (search_set and num in search_set) else WHITE
                        cv.putText(
                            self.img_data_cache,
                            str(lut[num]),
                            (int(row_x[j]), int(row_y[j])),
                            cv.FONT_HERSHEY_SIMPLEX,
                            font_size,
                            textcolor,
                            thickness=2)
            self.data_dirty = False

        if img is None:
            img = numpy.zeros(self.img_shape, numpy.uint8)
        cv.bitwise_or(img, self.img_data_cache, img)
        return img

    def render_annotate(self, img):
        for (col, row), annotation in self.annotate.items():
            img_xy = self.bitxy_to_imgxy((col, row))
            x, y = img_xy
            r, g, b = annotation.get("color", (255, 80, 0))
            color = (b, g, r)
            thickness = annotation.get("thickness", 2)
            radius = annotation.get("radius", self.config.radius + 1)
            # covers up bit definition
            # cv.circle(img, img_xy, int(self.config.radius), color, thickness)
            cv.rectangle(img, (x - radius, y - radius), (x + radius, y + radius), color, thickness)

    def grid_hit_test(self, img_xy, threshold=10):
        img_x, img_y = img_xy
        H, W = self.img_height, self.img_width
        
        # Check Verticals
        for i, l in enumerate(self._grid_lines_v):
             # Endpoints (prioritize handles)
             if abs(l.start - img_x) < threshold and img_y < threshold:
                  return (i, 'start', True)
             if abs(l.end - img_x) < threshold and abs(img_y - H) < threshold:
                  return (i, 'end', True)
             # Midpoint Handle (approx center of view or image?? Image for now)
             # Center of image handle for 'both' selection
             mid_y = H / 2
             mid_x = l.get_at(mid_y, H)
             if abs(mid_x - img_x) < threshold and abs(img_y - mid_y) < threshold:
                  return (i, 'both', True)

        for i, l in enumerate(self._grid_lines_h):
             if abs(l.start - img_y) < threshold and img_x < threshold:
                  return (i, 'start', False)
             if abs(l.end - img_y) < threshold and abs(img_x - W) < threshold:
                  return (i, 'end', False)
             mid_x = W / 2
             mid_y = l.get_at(mid_x, W)
             if abs(mid_y - img_y) < threshold and abs(img_x - mid_x) < threshold:
                  return (i, 'both', False)

        # Check Bodies
        for i, l in enumerate(self._grid_lines_v):
             line_x = l.get_at(img_y, H)
             if abs(line_x - img_x) < threshold:
                  return (i, 'both', True)

        for i, l in enumerate(self._grid_lines_h):
             line_y = l.get_at(img_x, W)
             if abs(line_y - img_y) < threshold:
                  return (i, 'both', False)
        
        return None

    def add_bit_column(self, img_x):
        idx = self._add_bit_column_internal(img_x)
        if idx is not None:
             cmd = AddColumnCommand(self, img_x)
             cmd.added_idx = idx
             self.history.push(cmd)
             return True
        return False

    def _add_bit_column_internal(self, img_x):
        for l in self._grid_lines_v:
             if int(l.start) == int(img_x) and int(l.end) == int(img_x):
                  return None

        new_line = GridLine(img_x, img_x)
        for i, l in enumerate(self._grid_lines_v):
            if img_x < l.start:
                self._grid_lines_v.insert(i, new_line)
                break
        else:
            i = len(self._grid_lines_v)
            self._grid_lines_v.append(new_line)

        self._invalidate_geometry()
        self.__data = numpy.insert(self.__data, i, False, axis=1)
        if self.nor_error_mask.shape[0] == self.__data.shape[0]:
            self.nor_error_mask = numpy.insert(self.nor_error_mask, i, False, axis=1)
        else:
            self.nor_error_mask = numpy.zeros(self.__data.shape, dtype=bool)
        if self.low_conf_mask.shape[0] == self.__data.shape[0]:
            self.low_conf_mask = numpy.insert(self.low_conf_mask, i, False, axis=1)
            self.bit_confidence = numpy.insert(self.bit_confidence, i, 1.0, axis=1)
        else:
            self.low_conf_mask = numpy.zeros(self.__data.shape, dtype=bool)
            self.bit_confidence = numpy.ones(self.__data.shape, dtype=numpy.float32)
        self._mark_data_changed()
        if self.bit_height > 0:
            self.read_data([(i, tmp_y) for tmp_y in range(self.bit_height)])
        return i

    def add_bit_row(self, img_y):
        idx = self._add_bit_row_internal(img_y)
        if idx is not None:
             cmd = AddRowCommand(self, img_y)
             cmd.added_idx = idx
             self.history.push(cmd)
             return True
        return False

    def _add_bit_row_internal(self, img_y):
        for l in self._grid_lines_h:
             if int(l.start) == int(img_y) and int(l.end) == int(img_y):
                  return None

        new_line = GridLine(img_y, img_y)
        for i, l in enumerate(self._grid_lines_h):
            if img_y < l.start:
                self._grid_lines_h.insert(i, new_line)
                break
        else:
            i = len(self._grid_lines_h)
            self._grid_lines_h.append(new_line)

        self._invalidate_geometry()
        self.__data = numpy.insert(self.__data, i, False, axis=0)
        if self.nor_error_mask.shape[1] == self.__data.shape[1]:
            self.nor_error_mask = numpy.insert(self.nor_error_mask, i, False, axis=0)
        else:
            self.nor_error_mask = numpy.zeros(self.__data.shape, dtype=bool)
        if self.low_conf_mask.shape[1] == self.__data.shape[1]:
            self.low_conf_mask = numpy.insert(self.low_conf_mask, i, False, axis=0)
            self.bit_confidence = numpy.insert(self.bit_confidence, i, 1.0, axis=0)
        else:
            self.low_conf_mask = numpy.zeros(self.__data.shape, dtype=bool)
            self.bit_confidence = numpy.ones(self.__data.shape, dtype=numpy.float32)
        self._mark_data_changed()
        if self.bit_width > 0:
            self.read_data([(tmp_x, i) for tmp_x in range(self.bit_width)])
        return i

    def del_bit_column(self, bit_x):
        res = self._del_bit_column_internal(bit_x)
        if res:
             cmd = DeleteColumnCommand(self, bit_x)
             cmd.saved_line, cmd.saved_data = res
             self.history.push(cmd)
             return True
        return False

    def _del_bit_column_internal(self, bit_x):
        if bit_x >= self.bit_width:
            return None

        line = self._grid_lines_v[bit_x]
        col_data = self.__data[:, bit_x].copy()

        del self._grid_lines_v[bit_x]
        self.__data = numpy.delete(self.__data, bit_x, axis=1)
        if self.nor_error_mask.shape[1] > bit_x:
            self.nor_error_mask = numpy.delete(self.nor_error_mask, bit_x, axis=1)
        if self.low_conf_mask.shape[1] > bit_x:
            self.low_conf_mask = numpy.delete(self.low_conf_mask, bit_x, axis=1)
        if self.bit_confidence.shape[1] > bit_x:
            self.bit_confidence = numpy.delete(self.bit_confidence, bit_x, axis=1)
        self._invalidate_geometry()
        self._mark_data_changed()
        return (line, col_data)

    def _restore_bit_column_internal(self, idx, line, col_data):
        self._grid_lines_v.insert(idx, line)
        self.__data = numpy.insert(self.__data, idx, col_data, axis=1)
        if self.nor_error_mask.shape[0] == self.__data.shape[0]:
            self.nor_error_mask = numpy.insert(self.nor_error_mask, idx, False, axis=1)
        else:
            self.nor_error_mask = numpy.zeros(self.__data.shape, dtype=bool)
        if self.low_conf_mask.shape[0] == self.__data.shape[0]:
            self.low_conf_mask = numpy.insert(self.low_conf_mask, idx, False, axis=1)
            self.bit_confidence = numpy.insert(self.bit_confidence, idx, 1.0, axis=1)
        else:
            self.low_conf_mask = numpy.zeros(self.__data.shape, dtype=bool)
            self.bit_confidence = numpy.ones(self.__data.shape, dtype=numpy.float32)
        self._invalidate_geometry()
        self._mark_data_changed()
        if self.config.nor_mask_mode and self.bit_height > 0:
            self.update_nor_errors([(idx, y) for y in range(self.bit_height)])

    def del_bit_row(self, bit_y):
        res = self._del_bit_row_internal(bit_y)
        if res:
             cmd = DeleteRowCommand(self, bit_y)
             cmd.saved_line, cmd.saved_data = res
             self.history.push(cmd)
             return True
        return False

    def _del_bit_row_internal(self, bit_y):
        if bit_y >= self.bit_height:
            return None

        line = self._grid_lines_h[bit_y]
        row_data = self.__data[bit_y, :].copy()

        del self._grid_lines_h[bit_y]
        self.__data = numpy.delete(self.__data, bit_y, axis=0)
        if self.nor_error_mask.shape[0] > bit_y:
            self.nor_error_mask = numpy.delete(self.nor_error_mask, bit_y, axis=0)
        if self.low_conf_mask.shape[0] > bit_y:
            self.low_conf_mask = numpy.delete(self.low_conf_mask, bit_y, axis=0)
        if self.bit_confidence.shape[0] > bit_y:
            self.bit_confidence = numpy.delete(self.bit_confidence, bit_y, axis=0)
        self._invalidate_geometry()
        self._mark_data_changed()
        return (line, row_data)

    def _restore_bit_row_internal(self, idx, line, row_data):
        self._grid_lines_h.insert(idx, line)
        self.__data = numpy.insert(self.__data, idx, row_data, axis=0)
        if self.nor_error_mask.shape[1] == self.__data.shape[1]:
            self.nor_error_mask = numpy.insert(self.nor_error_mask, idx, False, axis=0)
        else:
            self.nor_error_mask = numpy.zeros(self.__data.shape, dtype=bool)
        if self.low_conf_mask.shape[1] == self.__data.shape[1]:
            self.low_conf_mask = numpy.insert(self.low_conf_mask, idx, False, axis=0)
            self.bit_confidence = numpy.insert(self.bit_confidence, idx, 1.0, axis=0)
        else:
            self.low_conf_mask = numpy.zeros(self.__data.shape, dtype=bool)
            self.bit_confidence = numpy.ones(self.__data.shape, dtype=numpy.float32)
        self._invalidate_geometry()
        self._mark_data_changed()
        if self.config.nor_mask_mode and self.bit_width > 0:
            self.update_nor_errors([(x, idx) for x in range(self.bit_width)])

    def sort_and_rebuild_grid(self, axis):
        """
        Sort grid lines and corresponding data columns/rows.
        Updates selected_indices to match new positions.
        axis: 1 for columns (vertical lines), 0 for rows (horizontal lines)
        Returns: map of old_index -> new_index
        """
        if axis == 1:
             lines = self._grid_lines_v
             sel_indices = self.selected_indices_v
             sel_line_attr = 'selected_line_v'
        else:
             lines = self._grid_lines_h
             sel_indices = self.selected_indices_h
             sel_line_attr = 'selected_line_h'

        n = len(lines)
        if n == 0:
             return {}

        order = sorted(range(n), key=lambda i: lines[i].start)
        new_lines = [lines[old_i] for old_i in order]
        idx_map = {old_i: new_i for new_i, old_i in enumerate(order)}

        if axis == 1:
             self._grid_lines_v = new_lines
             if self.__data.shape[1] == n:
                 self.__data = self.__data[:, order]
             if self.nor_error_mask.shape[1] == n:
                 self.nor_error_mask = self.nor_error_mask[:, order]
             if self.low_conf_mask.shape[1] == n:
                 self.low_conf_mask = self.low_conf_mask[:, order]
             if self.bit_confidence.shape[1] == n:
                 self.bit_confidence = self.bit_confidence[:, order]
        else:
             self._grid_lines_h = new_lines
             if self.__data.shape[0] == n:
                 self.__data = self.__data[order, :]
             if self.nor_error_mask.shape[0] == n:
                 self.nor_error_mask = self.nor_error_mask[order, :]
             if self.low_conf_mask.shape[0] == n:
                 self.low_conf_mask = self.low_conf_mask[order, :]
             if self.bit_confidence.shape[0] == n:
                 self.bit_confidence = self.bit_confidence[order, :]

        new_sel = {idx_map[old_i] for old_i in sel_indices if old_i in idx_map}
        if axis == 1:
             self.selected_indices_v = new_sel
             old_v = getattr(self, sel_line_attr)
             if old_v in idx_map:
                  setattr(self, sel_line_attr, idx_map[old_v])
        else:
             self.selected_indices_h = new_sel
             old_h = getattr(self, sel_line_attr)
             if old_h in idx_map:
                  setattr(self, sel_line_attr, idx_map[old_h])

        self._invalidate_geometry()
        self._mark_data_changed()
        if self.config.nor_mask_mode:
             self.update_nor_errors()
        return idx_map

    def move_bit_column(self, bit_x, new_img_x, relative=False, push_history=True):
        # Determine targets
        indices = [bit_x]
        if bit_x in self.selected_indices_v:
             indices = list(self.selected_indices_v)
        
        handle_type = self.selected_handle
        res_map = self._move_bit_column_internal(bit_x, new_img_x, relative, indices=indices, handle_type=handle_type)
        if res_map:
             if push_history:
                 cmd = MoveColumnCommand(self, bit_x, new_img_x, relative, indices=indices, handle_type=handle_type)
                 target_indices = indices
                 cmd.final_indices = [res_map[i] for i in target_indices if i in res_map]
                 if bit_x in res_map: cmd.final_idx = res_map[bit_x]
                 self.history.push(cmd)
             return True
        return False

    def _move_bit_column_internal(self, bit_x, new_img_x, relative=False, indices=None, handle_type=None):
        indices = indices if indices else [bit_x]
        valid_indices = [i for i in indices if 0 <= i < len(self._grid_lines_v)]
        if not valid_indices: return None

        # Calculate dx based on bit_x (the leader)
        primary_line = self._grid_lines_v[bit_x]
        if relative:
             dx = new_img_x 
        else:
             dx = new_img_x - primary_line.start
        
        if dx == 0: return None

        use_handle = handle_type if handle_type is not None else self.selected_handle

        # Apply move based on selected handle
        for i in valid_indices:
             line = self._grid_lines_v[i]
             if use_handle in ('start', 'both'):
                  line.start += dx
             if use_handle in ('end', 'both'):
                  line.end += dx
        
        # Sort and Rebuild
        idx_map = self.sort_and_rebuild_grid(axis=1)
        
        self.grid_dirty = True
        self.data_dirty = True
        return idx_map

    def move_bit_row(self, bit_y, new_img_y, relative=False, push_history=True):
        # Determine targets
        indices = [bit_y]
        if bit_y in self.selected_indices_h:
             indices = list(self.selected_indices_h)
             
        handle_type = self.selected_handle
        res_map = self._move_bit_row_internal(bit_y, new_img_y, relative, indices=indices, handle_type=handle_type)
        if res_map:
             if push_history:
                 cmd = MoveRowCommand(self, bit_y, new_img_y, relative, indices=indices, handle_type=handle_type)
                 target_indices = indices
                 cmd.final_indices = [res_map[i] for i in target_indices if i in res_map]
                 if bit_y in res_map: cmd.final_idx = res_map[bit_y]
                 self.history.push(cmd)
             return True
        return False

    def _move_bit_row_internal(self, bit_y, new_img_y, relative=False, indices=None, handle_type=None):
        indices = indices if indices else [bit_y]
        valid_indices = [i for i in indices if 0 <= i < len(self._grid_lines_h)]
        if not valid_indices: return None
             
        primary_line = self._grid_lines_h[bit_y]
        
        # Calculate delta
        if relative:
             dy = new_img_y 
        else:
             dy = new_img_y - primary_line.start
        
        if dy == 0: return None

        use_handle = handle_type if handle_type is not None else self.selected_handle

        # Apply move based on selected handle
        for i in valid_indices:
             line = self._grid_lines_h[i]
             if use_handle in ('start', 'both'):
                  line.start += dy
             if use_handle in ('end', 'both'):
                  line.end += dy
        
        # Sort and Rebuild
        idx_map = self.sort_and_rebuild_grid(axis=0)

        self.grid_dirty = True
        self.data_dirty = True
        return idx_map



    def grid_add_vertical_line(self, img_xy, do_autocenter=True):
        if do_autocenter:
            img_xy = self.auto_center(img_xy)

        img_x, img_y = img_xy
        # Check by proximity to line start
        for l in self._grid_lines_v:
             if abs(l.start - img_x) < 2:
                  return

        # only draw a single line if this is the first one
        if self.bit_width == 0 or self.group_cols == 1:
            self.add_bit_column(img_x)
        else:
            # set up auto draw
            start_i = 0
            if self.bit_width == 1:
                # use a float to reduce rounding errors
                self.step_x = (img_x - self._grid_lines_v[0].start) / \
                              (self.group_cols - 1)
                img_x = self._grid_lines_v[0].start
                start_i = 1
                self.update_radius()
            # draw a full set of self.group_cols
            for x in range(start_i, self.group_cols):
                draw_x = int(img_x + x * self.step_x)
                if draw_x > self.img_width:
                    break
                self.add_bit_column(draw_x)

    def grid_add_horizontal_line(self, img_xy, do_autocenter=True):
        if do_autocenter and not self.get_pixel(img_xy):
            print ('autocenter: miss!')
            return

        if do_autocenter:
            img_xy = self.auto_center(img_xy)

        img_x, img_y = img_xy
        for l in self._grid_lines_h:
             if abs(l.start - img_y) < 2:
                  return

        # only draw a single line if this is the first one
        if self.bit_height == 0 or self.group_rows == 1:
            self.add_bit_row(img_y)
        else:
            # set up auto draw
            start_i = 0
            if self.bit_height == 1:
                # use a float to reduce rounding errors
                self.step_y = (img_y - self._grid_lines_h[0].start) / \
                              (self.group_rows - 1)
                img_y = self._grid_lines_h[0].start
                start_i = 1
                self.update_radius()
            # draw a full set of self.group_rows
            for y in range(start_i, self.group_rows):
                draw_y = int(img_y + y * self.step_y)
                # only draw up to the edge of the image
                if draw_y > self.img_height:
                    break
                self.add_bit_row(draw_y)

    @property
    def img_width(self):
        return self.img_shape[1]
    @property
    def img_height(self):
        return self.img_shape[0]
    @property
    def img_channels(self):
        return self.img_shape[2]
    @property
    def img_shape(self):
        return self.img_original.shape

    @property
    def bit_width(self):
        return len(self._grid_lines_v)
    @property
    def bit_height(self):
        return len(self._grid_lines_h)

    @property
    def bit_n(self):
         return len(self._grid_lines_v) * len(self._grid_lines_h)

    def select_in_rect(self, rect, add=False):
        """
        Select handles within the given rectangle (x, y, w, h).
        Returns True if selection changed.
        """
        x, y, w, h = rect
        rx, ry = x + w, y + h
        # Ensure min/max
        min_x, max_x = min(x, rx), max(x, rx)
        min_y, max_y = min(y, ry), max(y, ry)
        
        start_hits = 0
        end_hits = 0
        
        # New selection sets
        new_sel_v = set(self.selected_indices_v) if add else set()
        new_sel_h = set(self.selected_indices_h) if add else set()
        
        # Check vertical lines
        for i, l in enumerate(self._grid_lines_v):
             # Check Start Handle (Top, y=0)
             # Handle radius ~6
             # Point (l.start, 0)
             sx, sy = int(l.start), 0
             if min_x <= sx <= max_x and min_y <= sy <= max_y:
                  new_sel_v.add(i)
                  start_hits += 1
                  
             # Check End Handle (Bottom, y=H)
             ex, ey = int(l.end), self.img_height
             if min_x <= ex <= max_x and min_y <= ey <= max_y:
                  new_sel_v.add(i)
                  end_hits += 1
        
        # Check horizontal lines
        for i, l in enumerate(self._grid_lines_h):
             # Start Handle (Left, x=0)
             # Point (0, l.start)
             sx, sy = 0, int(l.start)
             if min_x <= sx <= max_x and min_y <= sy <= max_y:
                  new_sel_h.add(i)
                  start_hits += 1
                  
             # End Handle (Right, x=W)
             ex, ey = self.img_width, int(l.end)
             if min_x <= ex <= max_x and min_y <= ey <= max_y:
                  new_sel_h.add(i)
                  end_hits += 1
        
        changed = (new_sel_v != self.selected_indices_v) or (new_sel_h != self.selected_indices_h)
        self.selected_indices_v = new_sel_v
        self.selected_indices_h = new_sel_h
        
        # Heuristic for handle type
        if start_hits > end_hits:
             self.selected_handle = 'start'
        elif end_hits > start_hits:
             self.selected_handle = 'end'
        elif start_hits > 0 or end_hits > 0:
             self.selected_handle = 'both'
        
        if changed:
             self.grid_dirty = True
             # Update legacy single selection
             self.selected_line_v = list(self.selected_indices_v)[0] if self.selected_indices_v else None
             self.selected_line_h = list(self.selected_indices_h)[0] if self.selected_indices_h else None
             
        return changed

    def iter_grid_intersections(self):
         mg_x, mg_y = self._calculate_grid_intersections()
         if mg_x.size == 0: return
         # Yield in order
         for i in range(len(self._grid_lines_v)):
              for j in range(len(self._grid_lines_h)):
                   yield ImgXY(mg_x[j, i], mg_y[j, i])

    def iter_bitxy(self):
        for bit_x in range(self.bit_width):
            for bit_y in range(self.bit_height):
                yield BitXY(bit_x, bit_y)