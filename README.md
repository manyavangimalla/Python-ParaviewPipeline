# ParaView Automated Rendering Pipeline

A fully-featured Python + ParaView pipeline that automates loading datasets, applying filters, configuring views/colormaps, and saving screenshots or animations — driven by a single YAML config file or CLI flags.

---

## Project Structure

```
paraview_pipeline/
├── render_pipeline.py      # Main pipeline engine (pvpython entry-point)
├── batch_render.py         # Folder-based batch renderer
├── generate_sample_data.py # Creates test VTK files (sphere, volume, time-series)
├── test_pipeline.py        # Unit + integration tests (plain Python / pytest)
├── pipeline_config.yaml    # Annotated example configuration
└── requirements.txt        # pip packages for helper scripts
```

---

## Quick Start

### 1 — Install dependencies

```bash
# Helper scripts only (not needed for pvpython itself)
pip install -r requirements.txt
```

### 2 — Generate sample data (optional)

```bash
python generate_sample_data.py
# → Creates data/sphere_volume.vtu, data/heat_volume.vtr, data/timestep_000*.vtp
```

### 3 — Run the pipeline (dry-run — no ParaView required)

```bash
python render_pipeline.py --dry-run
```

### 4 — Run with real ParaView

```bash
# With default built-in Wavelet source
pvpython render_pipeline.py

# With a custom YAML config
pvpython render_pipeline.py --config pipeline_config.yaml

# With specific files (no YAML editing needed)
pvpython render_pipeline.py --datasets data/*.vtu --output renders/ --resolution 3840x2160

# Enable animation output
pvpython render_pipeline.py --config pipeline_config.yaml --animate

# Verbose debug logging
pvpython render_pipeline.py --verbose
```

### 5 — Batch render a whole folder

```bash
pvpython batch_render.py --input ./data --pattern "*.vtu" --output ./renders
pvpython batch_render.py --input ./data --pattern "*.vts" --output ./renders --animate
```

---

## Configuration Reference (`pipeline_config.yaml`)

```yaml
pipeline:
  name: "My Simulation Render"
  mode: offscreen          # offscreen | interactive
  server: null             # null = built-in; "host:11111" for remote pvserver
  log_file: pipeline.log

datasets:                  # Rendered independently (good for time-series batches)
  - id: ds_wavelet
    type: builtin          # builtin | file | series
    source: Wavelet        # Wavelet | Sphere | Box
    label: "Wavelet Demo"

  # - id: ds_cfd
  #   type: file
  #   path: data/sim_final.vtu
  #   label: "CFD Run"

filters:                   # Applied in order; input = dataset/prior filter id
  - id: contour_01
    input: ds_wavelet
    type: Contour          # Contour | Clip | Slice | Threshold | Calculator
    params:
      ContourBy: ["POINTS", "RTData"]
      Isosurfaces: [150.0, 200.0]

views:
  - id: view_main
    type: RenderView
    background: [0.08, 0.08, 0.12]
    camera:
      position:    [0, 0, 280]
      focal_point: [0, 0, 0]
      view_up:     [0, 1, 0]
    representations:
      - source_id: contour_01
        colorby:   ["POINTS", "RTData"]
        opacity:   1.0

outputs:
  directory: renders
  screenshots:
    - view_id:  view_main
      filename: "render_{dataset}_{timestamp}.png"
      resolution: [1920, 1080]

animation:
  enabled: false
  start_time: 0.0
  end_time:   1.0
  frame_rate: 24
  output_format: mp4       # mp4 | ogv | avi | image_series

colormaps:
  RTData:
    preset: "Cool to Warm"
    log_scale: false
    range: auto            # auto | [min, max]
```

---

## Supported Filters

| Config `type`       | ParaView Filter         |
|---------------------|------------------------|
| `Contour`           | Isosurface extraction  |
| `Clip`              | Half-space clip        |
| `Slice`             | Planar slice           |
| `Threshold`         | Scalar range filter    |
| `Calculator`        | Expression evaluator   |
| `StreamTracer`      | Streamlines / pathlines|
| `Glyph`             | Vector arrows / glyphs |
| `ExtractSurface`    | Volume → surface mesh  |
| `WarpByVector`      | Mesh deformation       |
| `CellDatatoPointData` | Attribute conversion |

---

## Remote / Parallel Rendering

Point `server` at a running `pvserver` to offload rendering to a cluster node or GPU server:

```yaml
pipeline:
  server: "gpu-node01:11111"
```

```bash
# On the server node:
pvserver --server-port=11111

# On your local machine:
pvpython render_pipeline.py --config pipeline_config.yaml
```

---

## Running Tests

```bash
# Plain Python (no ParaView needed — uses MockPipeline)
python test_pipeline.py

# Or with pytest
pip install pytest
pytest test_pipeline.py -v
```

---

## Output Filename Tokens

| Token         | Value                          |
|---------------|-------------------------------|
| `{dataset}`   | Dataset label (snake_case)    |
| `{timestamp}` | `YYYYMMDD_HHMMSS`             |
| `{view}`      | View id from config           |
