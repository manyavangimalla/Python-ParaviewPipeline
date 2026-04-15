"""
batch_render.py
===============
High-level wrapper that discovers datasets in a folder and fires
the pipeline for each one — no YAML editing required.

Usage:
    pvpython batch_render.py --input ./data --pattern "*.vtu" --output ./renders
    pvpython batch_render.py --input ./data --pattern "*.vts" --output ./renders --animate
    pvpython batch_render.py --input ./data --pattern "*.vtp" --preset "Viridis (matplotlib)"
    pvpython batch_render.py --input ./data --pattern "*.vtu" --dry-run --verbose
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

# Make sure the pipeline module is importable
sys.path.insert(0, str(Path(__file__).parent))
from render_pipeline import load_config, apply_cli_overrides, MockPipeline, logger

try:
    from render_pipeline import ParaViewPipeline, PARAVIEW_AVAILABLE
except ImportError:
    PARAVIEW_AVAILABLE = False


def discover_datasets(input_dir: str, pattern: str) -> list[dict]:
    """Return a list of dataset config dicts for all matching files."""
    search = os.path.join(input_dir, pattern)
    files  = sorted(glob.glob(search))
    if not files:
        logger.warning("No files matched: %s", search)
    else:
        logger.info("Discovered %d file(s) matching '%s'", len(files), search)
    datasets = []
    for i, f in enumerate(files):
        stem = Path(f).stem
        datasets.append({
            "id":     f"ds_{i:04d}",
            "type":   "file",
            "path":   f,
            "label":  stem,
        })
    return datasets


def build_batch_config(datasets: list[dict], output_dir: str, animate: bool,
                        resolution: list[int], preset: str = "Cool to Warm") -> dict:
    """Build a pipeline config dict for batch rendering."""
    config = {
        "pipeline": {
            "name": "Batch Render",
            "mode": "offscreen",
            "server": None,
            "log_file": "batch_render.log",
        },
        "datasets": datasets,
        "filters": [
            # Default: surface extraction so any input renders
            {
                "id":     "surface_{id}",
                "input":  "{id}",          # Placeholder — patched per dataset
                "type":   "ExtractSurface",
                "params": {},
            }
        ],
        "views": [
            {
                "id":          "view_main",
                "type":        "RenderView",
                "background":  [0.07, 0.07, 0.10],
                "background2": [0.18, 0.22, 0.35],   # gradient top stop
                "camera":      {},                     # auto-reset
                "representations": [
                    {
                        "source_id": "surface_{id}",
                        "colorby":   None,             # Use solid colour by default
                        "opacity":   1.0,
                        "show_scalar_bar": False,
                    }
                ],
            }
        ],
        "outputs": {
            "directory": output_dir,
            "screenshots": [
                {
                    "view_id":    "view_main",
                    "filename":   "render_{dataset}_{timestamp}.png",
                    "resolution": resolution,
                    "transparent_background": False,
                },
                {
                    "view_id":    "view_main",
                    "filename":   "render_{dataset}_iso_{timestamp}.png",
                    "resolution": resolution,
                    "transparent_background": False,
                    "camera":     {"preset": "iso", "distance": 250},
                },
            ],
        },
        "animation": {
            "enabled":       animate,
            "start_time":    0.0,
            "end_time":      1.0,
            "frame_rate":    24,
            "output_format": "mp4",
        },
        "colormaps": {
            "RTData":      {"preset": preset, "log_scale": False, "range": "auto"},
            "Pressure":    {"preset": preset, "log_scale": False, "range": "auto"},
            "Temperature": {"preset": preset, "log_scale": False, "range": "auto"},
            "Velocity":    {"preset": preset, "log_scale": False, "range": "auto"},
            "Vorticity":   {"preset": preset, "log_scale": False, "range": "auto"},
        },
    }
    return config


class BatchPipeline:
    """Iterates datasets and runs the pipeline engine per file."""

    def __init__(self, config: dict, dry_run: bool = False):
        self.config  = config
        self.dry_run = dry_run
        PipelineClass = MockPipeline if (dry_run or not PARAVIEW_AVAILABLE) else ParaViewPipeline
        self.engine_class = PipelineClass
        self.output_dir   = Path(config["outputs"]["directory"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self):
        logger.info("Batch mode: %d dataset(s)", len(self.config["datasets"]))
        batch_start   = time.time()
        succeeded     = []
        failed        = []

        for ds_cfg in self.config["datasets"]:
            ds_id  = ds_cfg["id"]
            label  = ds_cfg.get("label", ds_id)
            ds_start = time.time()
            logger.info("── [%s] %s", ds_id, ds_cfg.get("path", ds_cfg.get("source", "")))

            # Build a single-dataset config for this file
            single_cfg = dict(self.config)
            single_cfg["datasets"] = [ds_cfg]

            # Patch filter input to this dataset id and give filter a real id
            patched_filters = []
            for filt in self.config.get("filters", []):
                pf        = dict(filt)
                pf["id"]  = filt["id"].replace("{id}", ds_id)
                pf["input"]= filt["input"].replace("{id}", ds_id)
                patched_filters.append(pf)
            single_cfg["filters"] = patched_filters

            # Patch view representations
            patched_views = []
            for v in self.config.get("views", []):
                pv = dict(v)
                pv["representations"] = [
                    {**r, "source_id": r["source_id"].replace("{id}", ds_id)}
                    for r in v.get("representations", [])
                ]
                patched_views.append(pv)
            single_cfg["views"] = patched_views

            engine = self.engine_class(single_cfg)
            try:
                engine.run()
                elapsed = time.time() - ds_start
                logger.info("   ✓ '%s' completed in %.1f s", label, elapsed)
                succeeded.append({"id": ds_id, "label": label,
                                  "elapsed_s": round(elapsed, 2)})
            except Exception as exc:
                logger.error("Dataset '%s' failed: %s", ds_id, exc)
                failed.append({"id": ds_id, "label": label, "error": str(exc)})

        # Write a batch summary JSON
        total_elapsed = time.time() - batch_start
        summary = {
            "total_datasets": len(self.config["datasets"]),
            "succeeded":      len(succeeded),
            "failed":         len(failed),
            "total_elapsed_s": round(total_elapsed, 2),
            "details":        succeeded + failed,
        }
        summary_path = self.output_dir / "batch_summary.json"
        with open(summary_path, "w") as fh:
            json.dump(summary, fh, indent=2)
        logger.info("Batch summary → %s  (%d ok / %d failed)",
                    summary_path, len(succeeded), len(failed))


def main():
    p = argparse.ArgumentParser(description="Batch ParaView Renderer")
    p.add_argument("--input",   required=True,  help="Input directory")
    p.add_argument("--pattern", default="*.vtu", help="Glob pattern (default: *.vtu)")
    p.add_argument("--output",  default="renders", help="Output directory")
    p.add_argument("--resolution", default="1920x1080", help="WxH")
    p.add_argument("--animate", action="store_true", help="Save animation per dataset")
    p.add_argument("--dry-run", action="store_true", help="Validate without rendering")
    p.add_argument("--verbose", action="store_true", help="Debug-level logging")
    p.add_argument("--preset",  default="Cool to Warm",
                   help="Colormap preset to apply to all arrays (default: Cool to Warm)")
    args, _ = p.parse_known_args()

    if getattr(args, "verbose", False):
        import logging
        logger.setLevel(logging.DEBUG)

    w, h = args.resolution.lower().split("x")
    datasets = discover_datasets(args.input, args.pattern)
    if not datasets:
        print("No datasets found. Exiting.")
        return

    config = build_batch_config(
        datasets    = datasets,
        output_dir  = args.output,
        animate     = args.animate,
        resolution  = [int(w), int(h)],
        preset      = args.preset,
    )

    pipeline = BatchPipeline(config, dry_run=args.dry_run)
    pipeline.run()


if __name__ == "__main__":
    main()
