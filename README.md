# MahakalDrawer

Turn any image into a realistic hand-drawn animation using Python Turtle — automatic edge detection, vector path optimization, pencil sketch or neon glow effects, and a smooth reveal into the original photo. Exports as GIF and MP4.

Works with portraits, logos, animals, cars, buildings, line art, digital paintings — any image, no code changes required.

---

## Features

- **Fully automatic pipeline**: drop an image in `assets/` or pass a path — no per-image tuning needed
- **Smart preprocessing**: denoising, CLAHE contrast enhancement, adaptive threshold + Canny edge fusion
- **Vectorization**: contour extraction, Douglas-Peucker curve simplification, JSON path export
- **Path optimization**: KDTree-based fragment merging, greedy nearest-neighbor stroke ordering, performance point-cap
- **Fullscreen Turtle rendering**: autoscaled, centered, buffered (`tracer(0)` + batched updates) for smooth animation even at 10,000+ points
- **Pencil sketch effect**: jittered strokes, simulated pressure, multi-pass layered graphite buildup (white → dark → lighter)
- **Neon glow effect**: multi-layer additive glow simulation, configurable color, smooth pulse animation
- **Reveal**: crossfades the finished line drawing into the original photo
- **Keyboard controls**: pause/resume, restart, speed up/down, screenshot, exit
- **Export**: GIF and MP4 animation output

---

## Requirements

- Python 3.12+
- Windows, macOS, or Linux
- [Ghostscript](https://github.com/ArtifexSoftware/ghostpdl-downloads/releases) (required for canvas frame capture / GIF/MP4 export)

---

## Installation

```bash
git clone <your-repo-url>
cd MahakalDrawer

python -m venv venv
# Windows:
venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Install Ghostscript separately (needed for frame recording/export) and ensure its `bin` folder is on your system `PATH`. Verify with:

```bash
gswin64c --version   # Windows
gs --version          # macOS/Linux
```

---

## Usage

**Option 1 — auto-detect from `assets/`:**

Place any supported image in the `assets/` folder, then run:

```bash
python main.py
```

**Option 2 — explicit path:**

```bash
python main.py path/to/your/image.jpg
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`

---

## Controls

| Key       | Action                  |
|-----------|--------------------------|
| `Space`   | Pause / resume           |
| `R`       | Restart animation        |
| `Esc`     | Exit                      |
| `+` / `-` | Speed up / slow down      |
| `S`       | Save screenshot           |

---

## Output

All results are written to `output/`:

- `paths.json` — extracted and optimized vector paths
- `animation.gif` — exported GIF animation
- `animation.mp4` — exported MP4 video
- `screenshots/` — on-demand screenshots (via `S` key)

---

## Configuration

Every tunable value lives in `config.py`, organized by module (`PreprocessConfig`, `VectorizeConfig`, `OptimizeConfig`, `RendererConfig`, `SketchConfig`, `NeonConfig`, `RevealConfig`, `ControlsConfig`, `RecorderConfig`). No thresholds or magic numbers exist elsewhere in the codebase.

Key toggles:

```python
CONFIG.preprocess.remove_background = True   # strip background via rembg
CONFIG.sketch.enabled = True                  # pencil sketch effect
CONFIG.neon.enabled = False                   # neon glow effect (takes priority if both enabled)
CONFIG.reveal.enabled = True                  # fade to original photo at the end
```

---

python main.py assets/tiger.jpg --effect neon
python main.py assets/tiger.jpg --effect sketch
python main.py assets/tiger.jpg --effect plain
python main.py --effect neon                      # auto-detects image from assets/
python main.py assets/tiger.jpg                    # uses config.py's default effect_mode