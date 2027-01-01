# rompar

Masked ROM optical & SEM data extraction toolkit.

Latest version:

  https://github.com/ProximaV/rompar

Original version by Adam Laurie, with significant contributions by John McMaster, Caitlin Morgan, Jessy Exum, and contributors.

Rompar is an interactive and automated computer-vision tool for assembling microscope die mosaics, aligning bit grids across large or slightly skewed dies, and extracting binary data from mask ROM images. Pull requests and contributions are welcome.

---

## Current Status & Key Features

* **Microscope Tile Stitching (`stitch.py`)**: Standalone CLI & library module (`rompar.stitch`) that assembles overlapping `y-x.<ext>` microscope tile grids into a single sub-pixel aligned, wordline-leveled mosaic ready for Rompar.
* **Group-Aware Auto-Detect Grid (`Ctrl+G` / `--auto-grid`)**: Automatically detects ROM bit columns and wordline rows using your `Cols/Grp` and `Rows/Grp` architecture settings. Enforces uniform bit pitch within each group while tracking 2D skew/keystone tilt, centering on solid spots or hollow via craters, and filtering out power rails, ground-via columns, and peripheral select-transistor guides.
* **Gradient-Immune Adaptive Bit Detection (`Alt+A`)**: Classifies `1` and `0` bits under uneven microscope illumination and lens vignetting using multi-scale morphological White Top-Hat filtering and tiled bimodal Otsu/Bayes local thresholding (with instant toggle back to classic global thresholding).
* **Low-Confidence Bit Highlighting & Review (`U`, `F3`, `C`)**: Computes a per-bit confidence score in `[0, 1]`, highlights ambiguous bits in **Orange** below an adjustable `Conf:` threshold, and lets you step directly through uncertain bits with `F3` to flip (`Left Click`) or confirm (`C`) them.
* **Interactive Skew Handles & Multi-Select**: Grid lines feature start, midpoint, and end handles in Grid Edit Mode so tilted or keystone-distorted columns and rows can be skewed individually or as a box-selected group.
* **Full Undo / Redo (`Ctrl+Z` / `Ctrl+Y`)**: Command-stack history covering manual bit toggles, grid line additions/deletions, single and multi-handle skew/move drags, and automatic grid detection.
* **High-Performance Viewport-Culled Overlay Engine**: Hardware-cached base image layers paired with a viewport-culled, isotropic Level-of-Detail (LOD) Qt overlay item and single-bit dirty-rect updates—delivering smooth real-time panning, zooming, and radius tuning on 200+ megapixel stitched images (`50,000`–`250,000+` bits).

---

## Installing

### Ubuntu / Debian

```bash
sudo apt-get install python3-pyqt5 python3-venv
pip3 install numpy opencv-python
```

### Windows

```powershell
git clone https://github.com/ProximaV/rompar
cd rompar
python -m venv env
env\Scripts\activate
pip install numpy opencv-python pyqt5
python rompar.py file.jpg 16 8
```

*(When installed as a Python package via `pip install .`, `romparqt` can be used in place of `python rompar.py`.)*

---

## Microscope Tile Stitching (`stitch.py`)

Before opening a multi-tile die capture in Rompar, use `stitch.py` to assemble raw overlapping microscope tiles into a single aligned image.

### Input Tile Naming Format

Place all tile images in a directory named as `y-x.<ext>`, where:
* `y` is the row index (top to bottom)
* `x` is the column index (left to right)
* `<ext>` is `.tif`, `.tiff`, `.png`, `.bmp`, `.jpg`, or `.jpeg`

For example, a `9 × 21` capture grid contains tiles `0-0.tif` through `8-20.tif` (or `1-1.tif` through `9-21.tif`).

### How It Works

1. **Vignetting-Immune ZNCC Registration**: Applies high-pass illumination normalization and computes exact full-overlap Zero-mean Normalized Cross-Correlation (ZNCC) surfaces via cropped-strip FFTs and 64-bit integral images.
2. **Periodic Lattice Disambiguation**: Evaluates multi-peak `2×2` quad loop-closure consensus so repetitive ROM bit arrays never alias by one column or wordline pitch.
3. **Stage-Gap Bridging**: Automatically detects occasional non-overlapping stage gaps and bridges them cleanly through adjacent rows and columns in the 2D tile graph.
4. **4-DOF Similarity Solver & Wordline Leveling**: Runs multi-pass sub-pixel correspondence refinement and a Huber-weighted Gauss-Newton global solver for per-tile translation, micro-rotation, and focus-magnification scale, followed by automatic global horizontal wordline leveling.
5. **Low-Memory Strip Blending**: Composites 250+ megapixel mosaics in horizontal strips using sharp-center distance feathering that favors crisp tile interiors over lens-vignetted edges.

### Stitcher Usage

```bash
# Stitch a directory of y-x.tif tiles into <input_dir>/stitched.jpg
python stitch.py "examples/example for stitching"

# Specify custom output path, JPEG quality, thread count, and alignment diagnostics JSON
python stitch.py "examples/example for stitching" -o stitched_rom.jpg -q 95 -j 8 --meta stitch_report.json
```

### Stitcher CLI Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `input_dir` | *(required)* | Directory containing `y-x.<ext>` (row-column) tile images |
| `-o`, `--output <PATH>` | `<input_dir>/stitched.jpg` | Output stitched image path (`.jpg`, `.png`, `.tif`, etc.) |
| `-q`, `--quality <1-100>` | `95` | JPEG quality when saving `.jpg` / `.jpeg` output |
| `--max-overlap <FLOAT>` | `0.35` | Maximum expected fractional overlap between adjacent tiles |
| `--max-drift <FLOAT>` | `0.28` | Maximum lateral row-to-row X drift as a fraction of tile width |
| `--no-auto-level` | `False` | Disable automatic global rotation leveling of horizontal ROM wordlines |
| `--no-equalize` | `False` | Disable automatic flat-field vignetting and per-tile seam gain/offset tone leveling |
| `--normalize-contrast` | `False` | Apply smooth local dynamic-range contrast normalization across the stitched mosaic |
| `-j`, `--threads <INT>` | CPU count | Worker threads for parallel tile loading and FFT correlation |
| `--meta <JSON>` | *(none)* | Write seam residual metrics and alignment diagnostics to a JSON file |

---

## Rompar Usage

### Starting & Loading Projects

Start a new project from a ROM image with `<BITS PER GROUP>` (`cols_per_group`) and `<ROWS PER GROUP>` (`rows_per_group`):

```bash
python rompar.py <IMAGE> <BITS_PER_GROUP> <ROWS_PER_GROUP>
```

Start a new project and automatically detect the ROM grid immediately on launch:

```bash
python rompar.py "examples/example for stitching/stitched.jpg" 8 2 --auto-grid
```

Open an existing saved Rompar grid project (`.json`):

```bash
python rompar.py --load <GRIDFILE.json>
```

Specify worker thread count or shift an existing grid onto a similar die capture:

```bash
python rompar.py <IMAGE> 16 8 -j 8
python rompar.py <NEW_DIE_IMAGE> --load <GRIDFILE.json> --dx 12 --dy -4
```

### Rompar CLI Options

| Option | Description |
| :--- | :--- |
| `image` | Input ROM image path (required unless `--load` is used) |
| `cols_per_group` | Number of bit columns per group (e.g., `8` or `16`) |
| `rows_per_group` | Number of wordline rows per group (e.g., `2`, `4`, or `8`) |
| `--load <GRIDFILE>` | Load a saved `.json` Rompar project |
| `--auto-grid` | Automatically detect ROM grid columns and rows on startup |
| `--conf-thresh <FLOAT>` | Low-confidence Orange warning threshold in `[0.00, 0.95]` (default: `0.30`) |
| `--radius <INT>` | Sampling & display circle radius in pixels |
| `--bit-thresh-div <INT>` | Classic mode bit-set area threshold divisor |
| `--pix-thresh <INT>` | Classic mode pixel intensity threshold minimum |
| `--dilate <INT>` | Classic mode morphological dilation kernel size |
| `--erode <INT>` | Classic mode morphological erosion kernel size |
| `--dx <INT>`, `--dy <INT>` | Shift loaded grid coordinates relative to the image by `(dx, dy)` pixels |
| `--txt <TXTFILE>` | Override bit values from a plain-text `0`/`1` dump file |
| `--annotate <JSON>` | Highlight specific `"col,row"` cells with custom RGB colors from JSON |
| `-j`, `--threads <INT>` | Worker thread count for parallel operations (default: `4`) |
| `--debug` | Enable verbose debug output |

---

## Interactive Workflow & Controls

### 1. Automatic Grid Detection
* Set **`Cols/Grp:`** and **`Rows/Grp:`** in the top toolbar to match the physical bit-group and wordline-pair grouping of the ROM die.
* Click **`Auto Grid`** (or press **`Ctrl+G`**) to detect the full-image grid automatically, including bit radius and group-to-group spacing.
* To detect a grid within a specific sub-array only, `Shift+Left-Drag` a selection box around the target region in Grid Edit Mode (or zoom/pan the viewport to it) and press **`Ctrl+Shift+G`**.
* Auto-Grid pushes onto the Undo stack, so **`Ctrl+Z`** cleanly restores the previous grid at any time.

### 2. Manual Grid Editing & Line Skewing (`Grid Edit Mode`)
* **Add Lines**: `Left Click` on empty space to add a vertical column line; `Right Click` to add a horizontal row line (hold `Shift` while clicking to auto-center on bright target features).
* **Skew & Move Handles**: Each grid line displays handles at its **start** (top/left), **midpoint** (moves both ends together), and **end** (bottom/right).
* **Multi-Handle Selection**:
  * `Left Click` a handle to select a single line end.
  * `Ctrl+Left Click` handles to toggle multiple rows or columns in the selection.
  * `Shift+Left-Drag` a box around multiple start or end handles to select them as a group (`Ctrl+Shift+Left-Drag` adds to the current selection).
* **Adjusting Skew**: Drag any selected handle (real-time green preview lines track the drag before committing on release) or nudge selected handles 1 pixel at a time with the **Arrow keys** (`Left` / `Right` / `Up` / `Down`).

### 3. Adaptive Bit Detection & Low-Confidence Review (`Data Edit Mode`)
* **Adaptive vs. Classic Detection**: Press **`Alt+A`** (or toggle *Data → Adaptive Bit Detection (Local Contrast)*) to switch between illumination-invariant local-contrast classification and classic global thresholding (`Dilate`, `Erode`, `Bit Thresh`, `Pix Thresh`).
* **Confidence Threshold**: Adjust **`Conf:`** in the top toolbar (`0.00`–`0.95`, default `0.30`) to control how strictly borderline bits are flagged, or press **`U`** to toggle Orange highlighting on/off.
* **Fast Bit Review**:
  1. Press **`F3`** (*Data → Next Low-Confidence Bit*) to jump to and center the view on the next uncertain bit with row/column crosshairs selected.
  2. In `Data Edit Mode`, **`Left Click`** the bit to flip its `0`/`1` state (which also marks it reviewed), or press **`C`** (*Data → Confirm Low-Confidence Bit*) to accept its current detected value and clear the Orange warning.
  3. **`Right Click`** any bit in `Data Edit Mode` to highlight its row/column group.
* **Undo / Redo**: Press **`Ctrl+Z`** to undo and **`Ctrl+Y`** to redo any data toggle or grid modification.

### Bit Circle Colors

* **Green**: Detected `"1"` bit (bright spot / active via)
* **Blue**: Detected `"0"` bit (dark spot / absent via)
* **Orange**: Low-confidence bit (confidence score below `Conf:` threshold; review with `F3`, toggle with `Left Click`, or confirm with `C`)
* **Red / White**: Currently selected bit group / row-column crosshairs
* **Cyan**: In *NOR Mask ROM* mode, indicates the paired bit to the right is not the logical opposite of the current bit

---

## Post-Processing & Additional Resources

* Although the Qt UI has evolved substantially since the original release, Adam Laurie's [original walked-through example](http://adamsblog.rfidiot.org/2013/01/fun-with-masked-roms.html) remains a great introduction to optical mask ROM extraction.
* Check *Help → About / Manual* inside Rompar for built-in reference notes and menu shortcuts.
* Extracted ROM bit dumps can be post-processed and descrambled into final binaries using [zorrom](https://github.com/SiliconAnalysis/zorrom).

Enjoy!  
Adam & Rompar contributors.

---

## Release History

### 2.3.0
* Microscope tile stitcher (`stitch.py` / `rompar.stitch`) with ZNCC FFT registration, `2×2` loop-closure disambiguation, stage-gap bridging, 4-DOF similarity refinement, and global wordline auto-leveling
* Group-aware automatic ROM grid detection (`Auto Grid`, `Ctrl+G`, `Ctrl+Shift+G`, `--auto-grid`) with skew/keystone tracking, via-crater centering, and rail/guide filtering
* Gradient-immune adaptive local-contrast `1`/`0` bit classification (`Alt+A`)
* Per-bit confidence scoring, **Orange** low-confidence bit highlighting (`U`, `Conf:`, `--conf-thresh`), and `F3` / `C` review workflow
* High-performance viewport-culled & isotropic LOD Qt scene overlay for real-time navigation and editing on 200+ MP stitched images

### 2.2.0
* Undo/Redo support (`Ctrl+Z`, `Ctrl+Y`)
* Vertical/Horizontal line skewing (start/end/midpoint handle & box-selection support)
* Performance improvements and multi-threading (`-j` / `--threads`)

### 2.1.0
* Better command line error handling
* Improved similar die import options: `--dx` / `--dy`
* Bug fix: fix crash on bit groups of size 1
* Windows installer

### 2.0.0
* Qt GUI major rewrite

### 1.0.0
* JSON save files instead of pickle
* `rompar` library

### 0.2.0
* Validate input better
* Misc code cleanup

### 0.1.0
* Adam Laurie original code
