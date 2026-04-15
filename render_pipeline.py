"""
ParaView Automated Dataset Rendering Pipeline
=============================================
Run with:  pvpython render_pipeline.py [--config pipeline_config.yaml]
Or import into a ParaView Python Shell for interactive use.

New in this version
-------------------
* Gradient background support (top/bottom colour stops)
* Scalar bar (colour-legend) per representation
* Tube filter added to the filter factory
* JSON render manifest written next to each screenshot
* Multi-angle camera preset shortcuts (front/back/top/bottom/left/right/iso)
* --preset / --colorby / --no-scalar-bar CLI flags
* Per-dataset elapsed-time reporting
"""

import os
import sys
import time
import argparse
import traceback
from pathlib import Path
from typing import Optional

# ── ParaView imports ──────────────────────────────────────────────────────────
try:
    import paraview
    from paraview.simple import (
        _DisableFirstRenderCameraReset,
        Connect,
        Disconnect,
        GetActiveSource,
        GetActiveView,
        GetLayout,
        GetRenderView,
        Hide,
        OpenDataFile,
        RenderAllViews,
        ResetCamera,
        SaveScreenshot,
        SaveAnimation,
        SetActiveSource,
        Show,
        Render,
        GetAnimationScene,
        Delete,
        GetSources,
        CreateRenderView,
        CreateLayout,
        ColorBy,
        GetColorTransferFunction,
        GetOpacityTransferFunction,
        HideAll,
        servermanager,
        # Filters
        Calculator,
        Contour,
        Clip,
        Slice,
        StreamTracer,
        Glyph,
        Threshold,
        ExtractSurface,
        WarpByVector,
        CellDatatoPointData,
        Tube,
        # Sources (for demo data)
        Sphere,
        Wavelet,
        Box,
        # Scalar bar
        GetScalarBar,
    )
    PARAVIEW_AVAILABLE = True
except ImportError:
    PARAVIEW_AVAILABLE = False
    print("[WARNING] ParaView not found. Running in MOCK/DRY-RUN mode.")
    print("          Install ParaView and use pvpython to render.")

# ── Config / YAML ─────────────────────────────────────────────────────────────
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    print("[WARNING] PyYAML not installed. Using built-in default config only.")

# ── Logging ───────────────────────────────────────────────────────────────────
import logging
from logging.handlers import RotatingFileHandler

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger("PVPipeline")


def setup_file_logging(log_path: Path):
    """Add rotating file handler to the logger."""
    handler = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(handler)
    logger.info("Logging to %s", log_path)


# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "pipeline": {
        "name": "AutoRender Pipeline",
        "mode": "offscreen",          # offscreen | interactive
        "server": None,               # None = built-in; "host:port" for remote
        "log_file": "pipeline.log",
    },
    "datasets": [
        {
            "id": "ds_wavelet",
            "type": "builtin",        # builtin | file | series
            "source": "Wavelet",      # ParaView source class name for builtins
            "label": "Wavelet Demo",
        }
    ],
    "filters": [
        {
            "id": "contour_01",
            "input": "ds_wavelet",
            "type": "Contour",
            "params": {"Isosurfaces": [150.0], "ContourBy": ["POINTS", "RTData"]},
        }
    ],
    "views": [
        {
            "id": "view_main",
            "type": "RenderView",
            "background": [0.1, 0.1, 0.15],
            "camera": {
                "position": [0, 0, 250],
                "focal_point": [0, 0, 0],
                "view_up": [0, 1, 0],
            },
            "representations": [
                {
                    "source_id": "contour_01",
                    "colorby": ["POINTS", "RTData"],
                    "opacity": 1.0,
                }
            ],
        }
    ],
    "outputs": {
        "directory": "renders",
        "screenshots": [
            {
                "view_id": "view_main",
                "filename": "render_{dataset}_{timestamp}.png",
                "resolution": [1920, 1080],
                "transparent_background": False,
            }
        ],
        "animations": [],             # Filled per-dataset if animate=True
    },
    "animation": {
        "enabled": False,
        "start_time": 0.0,
        "end_time": 1.0,
        "frame_rate": 24,
        "output_format": "mp4",       # mp4 | ogv | avi | image_series
    },
    "colormaps": {
        "RTData": {
            "preset": "Cool to Warm",
            "log_scale": False,
            "range": "auto",          # auto | [min, max]
        }
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: Optional[str] = None) -> dict:
    """Load and merge pipeline config from YAML file + defaults."""
    import copy
    config = copy.deepcopy(DEFAULT_CONFIG)
    if config_path and YAML_AVAILABLE:
        path = Path(config_path)
        if path.exists():
            with open(path, "r") as fh:
                user_cfg = yaml.safe_load(fh)
            config = deep_merge(config, user_cfg)
            logger.info("Loaded config from %s", path)
        else:
            logger.warning("Config file not found: %s – using defaults.", path)
    elif config_path and not YAML_AVAILABLE:
        logger.error("PyYAML not available. Cannot load %s", config_path)
    return config


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class ParaViewPipeline:
    """Manages the end-to-end ParaView rendering pipeline."""

    # ── Lazy builtin source factory ─────────────────────────────────────────
    @staticmethod
    def _builtin_sources() -> dict:
        """Return map of source-name → factory callable (needs ParaView)."""
        return {
            "Wavelet": Wavelet,
            "Sphere":  Sphere,
            "Box":     Box,
        }

    # ── Lazy filter factory ─────────────────────────────────────────────────
    @staticmethod
    def _filter_factory() -> dict:
        """Return map of filter-name → constructor (needs ParaView)."""
        return {
            "Contour":             Contour,
            "Clip":                Clip,
            "Slice":               Slice,
            "Threshold":           Threshold,
            "Calculator":          Calculator,
            "StreamTracer":        StreamTracer,
            "Glyph":               Glyph,
            "ExtractSurface":      ExtractSurface,
            "WarpByVector":        WarpByVector,
            "CellDatatoPointData": CellDatatoPointData,
            "Tube":                Tube,
        }

    # ── Camera angle presets ────────────────────────────────────────────────

    _CAMERA_PRESETS: dict = {
        "front":  {"position": [0, 0,  1], "focal_point": [0, 0, 0], "view_up": [0, 1, 0]},
        "back":   {"position": [0, 0, -1], "focal_point": [0, 0, 0], "view_up": [0, 1, 0]},
        "top":    {"position": [0,  1, 0], "focal_point": [0, 0, 0], "view_up": [0, 0,-1]},
        "bottom": {"position": [0, -1, 0], "focal_point": [0, 0, 0], "view_up": [0, 0, 1]},
        "left":   {"position": [-1, 0, 0], "focal_point": [0, 0, 0], "view_up": [0, 1, 0]},
        "right":  {"position": [ 1, 0, 0], "focal_point": [0, 0, 0], "view_up": [0, 1, 0]},
        "iso":    {"position": [1, 1, 1],  "focal_point": [0, 0, 0], "view_up": [0, 1, 0]},
    }

    def __init__(self, config: dict):
        self.config = config
        self.sources: dict = {}        # id → paraview proxy
        self.views: dict = {}          # id → view proxy
        self._render_manifest: list = []  # records of every produced file
        self.output_dir = Path(config["outputs"]["directory"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._dataset_label = "dataset"

    # ── Connection ──────────────────────────────────────────────────────────

    def connect(self):
        server = self.config["pipeline"].get("server")
        if server:
            host, port = server.split(":")
            logger.info("Connecting to pvserver at %s:%s …", host, port)
            Connect(host, int(port))
        else:
            logger.info("Using built-in ParaView server.")
        _DisableFirstRenderCameraReset()

    def disconnect(self):
        server = self.config["pipeline"].get("server")
        if server:
            Disconnect()

    # ── Dataset loading ─────────────────────────────────────────────────────

    def load_dataset(self, ds_cfg: dict):
        """Load a dataset from file or create a builtin source."""
        ds_type = ds_cfg.get("type", "file")
        ds_id   = ds_cfg["id"]
        label   = ds_cfg.get("label", ds_id)
        self._dataset_label = label.replace(" ", "_").lower()

        if ds_type == "builtin":
            source_name = ds_cfg["source"]
            factory = self._builtin_sources().get(source_name)
            if factory is None:
                raise ValueError(f"Unknown builtin source: {source_name}")
            proxy = factory()
            proxy.UpdatePipeline()
            logger.info("Created builtin source '%s' [%s]", source_name, ds_id)

        elif ds_type in ("file", "series"):
            path_pattern = ds_cfg["path"]
            files = sorted(Path(".").glob(path_pattern)) if "*" in path_pattern else [Path(path_pattern)]
            if not files:
                raise FileNotFoundError(f"No files matched: {path_pattern}")
            file_list = [str(f) for f in files]
            logger.info("Opening %d file(s) for dataset '%s'", len(file_list), ds_id)
            proxy = OpenDataFile(file_list if len(file_list) > 1 else file_list[0])
            proxy.UpdatePipeline()

        else:
            raise ValueError(f"Unknown dataset type: {ds_type}")

        self.sources[ds_id] = proxy
        return proxy

    # ── Filter application ──────────────────────────────────────────────────

    def apply_filter(self, filt_cfg: dict):
        """Create and configure a ParaView filter."""
        filt_type = filt_cfg["type"]
        filt_id   = filt_cfg["id"]
        input_id  = filt_cfg.get("input")
        params    = filt_cfg.get("params", {})

        input_proxy = self.sources.get(input_id)
        if input_proxy is None:
            raise ValueError(f"Filter '{filt_id}' references unknown input '{input_id}'")

        factory = self._filter_factory().get(filt_type)
        if factory is None:
            raise ValueError(f"Unsupported filter type: {filt_type}")

        SetActiveSource(input_proxy)
        proxy = factory(Input=input_proxy)

        # Apply parameters
        for key, val in params.items():
            try:
                setattr(proxy, key, val)
            except Exception as e:
                logger.warning("Could not set %s.%s = %s: %s", filt_type, key, val, e)

        proxy.UpdatePipeline()
        logger.info("Applied filter '%s' [%s] on '%s'", filt_type, filt_id, input_id)
        self.sources[filt_id] = proxy
        return proxy

    # ── View setup ──────────────────────────────────────────────────────────

    def setup_view(self, view_cfg: dict):
        """Configure a render view with camera, background, and representations."""
        view_id = view_cfg["id"]
        view    = CreateRenderView()

        # ── Background ───────────────────────────────────────────────────────
        bg = view_cfg.get("background", [0.1, 0.1, 0.15])
        bg2 = view_cfg.get("background2")  # optional gradient second colour
        if bg2:
            view.Background  = bg
            view.Background2 = bg2
            view.UseGradientBackground = True
            logger.debug("Gradient background enabled for view '%s'", view_id)
        else:
            view.Background = bg
            view.UseGradientBackground = False

        # ── Representations ──────────────────────────────────────────────────
        for rep_cfg in view_cfg.get("representations", []):
            src_id   = rep_cfg["source_id"]
            proxy    = self.sources.get(src_id)
            if proxy is None:
                logger.warning("Representation source '%s' not found – skipping.", src_id)
                continue

            rep = Show(proxy, view)
            rep.Opacity = rep_cfg.get("opacity", 1.0)

            # Representation type (Surface / Wireframe / Points / Volume …)
            rep_type = rep_cfg.get("representation")
            if rep_type:
                rep.Representation = rep_type

            # Color mapping
            colorby = rep_cfg.get("colorby")
            if colorby:
                ColorBy(rep, tuple(colorby))
                array_name = colorby[1]
                cfg_cm = self.config.get("colormaps", {}).get(array_name, {})
                self._apply_colormap(array_name, cfg_cm, proxy)

                # Scalar bar / colour legend
                if rep_cfg.get("show_scalar_bar", False):
                    self._show_scalar_bar(array_name, view, rep_cfg)

        # ── Camera ───────────────────────────────────────────────────────────
        cam = view_cfg.get("camera", {})
        # Support named angle shortcuts (front/back/top/iso …)
        cam_preset = cam.get("preset")
        if cam_preset:
            preset_cam = self._CAMERA_PRESETS.get(cam_preset.lower(), {})
            dist = cam.get("distance", 250)
            view.CameraPosition   = [c * dist for c in preset_cam.get("position", [0, 0, 1])]
            view.CameraFocalPoint = preset_cam.get("focal_point", [0, 0, 0])
            view.CameraViewUp     = preset_cam.get("view_up", [0, 1, 0])
            logger.debug("Camera preset '%s' applied to view '%s'", cam_preset, view_id)
        elif cam:
            view.CameraPosition   = cam.get("position", [0, 0, 250])
            view.CameraFocalPoint = cam.get("focal_point", [0, 0, 0])
            view.CameraViewUp     = cam.get("view_up", [0, 1, 0])
        else:
            ResetCamera(view)

        Render(view)
        self.views[view_id] = view
        logger.info("Set up view '%s'", view_id)
        return view

    # ── Scalar bar ──────────────────────────────────────────────────────────

    def _show_scalar_bar(self, array_name: str, view, rep_cfg: dict):
        """Add a scalar bar (colour legend) to a view."""
        try:
            lut = GetColorTransferFunction(array_name)
            sb  = GetScalarBar(lut, view)
            sb.Title            = rep_cfg.get("scalar_bar_title", array_name)
            sb.ComponentTitle   = ""
            sb.Visibility       = 1
            sb.Orientation      = rep_cfg.get("scalar_bar_orientation", "Vertical")
            sb.Position         = rep_cfg.get("scalar_bar_position", [0.87, 0.1])
            sb.Position2        = rep_cfg.get("scalar_bar_size",     [0.10, 0.7])
            logger.debug("Scalar bar shown for '%s' in view.", array_name)
        except Exception as exc:
            logger.warning("Could not show scalar bar for '%s': %s", array_name, exc)

    # ── Color mapping ───────────────────────────────────────────────────────

    def _apply_colormap(self, array_name: str, cm_cfg: dict, proxy=None):
        lut = GetColorTransferFunction(array_name)
        preset = cm_cfg.get("preset", "Cool to Warm")
        try:
            lut.ApplyPreset(preset, True)
        except Exception:
            pass  # Preset may not be available in all ParaView builds

        log_scale = cm_cfg.get("log_scale", False)
        lut.UseLogScale = 1 if log_scale else 0

        rng = cm_cfg.get("range", "auto")
        if rng != "auto" and isinstance(rng, (list, tuple)) and len(rng) == 2:
            lut.RescaleTransferFunction(rng[0], rng[1])

    # ── Screenshot output ───────────────────────────────────────────────────

    def save_screenshot(self, ss_cfg: dict):
        view_id   = ss_cfg["view_id"]
        view      = self.views.get(view_id)
        if view is None:
            logger.error("View '%s' not found for screenshot.", view_id)
            return

        # Optional camera-angle override per screenshot
        cam_override = ss_cfg.get("camera")
        if cam_override:
            preset = cam_override.get("preset")
            if preset:
                pc   = self._CAMERA_PRESETS.get(preset.lower(), {})
                dist = cam_override.get("distance", 250)
                view.CameraPosition   = [c * dist for c in pc.get("position", [0, 0, 1])]
                view.CameraFocalPoint = pc.get("focal_point", [0, 0, 0])
                view.CameraViewUp     = pc.get("view_up", [0, 1, 0])
                Render(view)

        timestamp  = time.strftime("%Y%m%d_%H%M%S")
        filename   = ss_cfg["filename"].format(
            dataset=self._dataset_label,
            timestamp=timestamp,
            view=view_id,
        )
        out_path   = str(self.output_dir / filename)
        resolution = ss_cfg.get("resolution", [1920, 1080])
        transparent= ss_cfg.get("transparent_background", False)

        SaveScreenshot(
            out_path,
            view,
            ImageResolution=resolution,
            TransparentBackground=transparent,
        )
        logger.info("Screenshot saved → %s", out_path)

        # Record in manifest
        self._render_manifest.append({
            "file":       out_path,
            "dataset":    self._dataset_label,
            "view":       view_id,
            "resolution": resolution,
            "timestamp":  timestamp,
        })
        return out_path

    # ── Animation output ────────────────────────────────────────────────────

    def save_animation(self, anim_cfg: dict, output_cfg: dict):
        if not anim_cfg.get("enabled", False):
            return

        scene = GetAnimationScene()
        scene.PlayMode    = "Sequence"
        scene.StartTime   = anim_cfg.get("start_time", 0.0)
        scene.EndTime     = anim_cfg.get("end_time", 1.0)
        scene.FrameRate   = anim_cfg.get("frame_rate", 24)

        fmt = anim_cfg.get("output_format", "mp4")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename  = f"animation_{self._dataset_label}_{timestamp}.{fmt}"
        out_path  = str(self.output_dir / filename)

        # First view in the view list drives the animation output
        first_view = next(iter(self.views.values()), None)
        if first_view:
            SaveAnimation(out_path, first_view, FrameRate=anim_cfg.get("frame_rate", 24))
            logger.info("Animation saved → %s", out_path)

    # ── Hookable helpers (overridden by MockPipeline) ───────────────────────

    def _render_all_views(self):
        """Trigger a render pass on all views."""
        RenderAllViews()

    def _delete_proxy(self, proxy):
        """Delete a single pipeline proxy."""
        Delete(proxy)

    # ── Cleanup ─────────────────────────────────────────────────────────────

    def cleanup(self):
        """Remove all created proxies to free memory."""
        for proxy in self.sources.values():
            try:
                self._delete_proxy(proxy)
            except Exception:
                pass
        self.sources.clear()
        self.views.clear()
        logger.info("Pipeline cleaned up.")

    # ── Main run ─────────────────────────────────────────────────────────────

    # ── JSON manifest ────────────────────────────────────────────────────────

    def _write_manifest(self):
        """Write a JSON file summarising every rendered output."""
        import json
        manifest_path = self.output_dir / "render_manifest.json"
        payload = {
            "pipeline":    self.config["pipeline"]["name"],
            "generated":   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "output_dir":  str(self.output_dir),
            "renders":     self._render_manifest,
        }
        with open(manifest_path, "w") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Render manifest → %s", manifest_path)

    # ── Main run ──────────────────────────────────────────────────────────────

    def run(self):
        """Execute the full pipeline for every configured dataset."""
        cfg = self.config
        start = time.time()
        logger.info("=" * 60)
        logger.info("Pipeline: %s", cfg["pipeline"]["name"])
        logger.info("=" * 60)

        self.connect()

        total_renders = 0
        n_datasets    = len(cfg.get("datasets", []))

        for ds_idx, ds_cfg in enumerate(cfg.get("datasets", []), start=1):
            ds_id    = ds_cfg["id"]
            ds_start = time.time()
            logger.info("── [%d/%d] Dataset: %s ──────────────────────────",
                        ds_idx, n_datasets, ds_id)
            try:
                self.load_dataset(ds_cfg)
            except Exception as exc:
                logger.error("Failed to load dataset '%s': %s", ds_id, exc)
                logger.debug(traceback.format_exc())
                continue

            # Filters scoped to this dataset's sources
            for filt_cfg in cfg.get("filters", []):
                if filt_cfg.get("input") in self.sources:
                    try:
                        self.apply_filter(filt_cfg)
                    except Exception as exc:
                        logger.error("Filter '%s' failed: %s", filt_cfg["id"], exc)
                        logger.debug(traceback.format_exc())

            # Views
            for view_cfg in cfg.get("views", []):
                try:
                    self.setup_view(view_cfg)
                except Exception as exc:
                    logger.error("View '%s' failed: %s", view_cfg["id"], exc)
                    logger.debug(traceback.format_exc())

            self._render_all_views()

            # Screenshots
            for ss_cfg in cfg["outputs"].get("screenshots", []):
                try:
                    self.save_screenshot(ss_cfg)
                    total_renders += 1
                except Exception as exc:
                    logger.error("Screenshot failed: %s", exc)
                    logger.debug(traceback.format_exc())

            # Animation
            self.save_animation(cfg.get("animation", {}), cfg.get("outputs", {}))

            ds_elapsed = time.time() - ds_start
            logger.info("   Dataset '%s' completed in %.1f s", ds_id, ds_elapsed)

            self.cleanup()

        # Write summary manifest
        self._write_manifest()

        elapsed = time.time() - start
        logger.info("=" * 60)
        logger.info("Done. %d render(s) in %.1f s  →  %s", total_renders, elapsed, self.output_dir)
        logger.info("=" * 60)
        self.disconnect()


# ─────────────────────────────────────────────────────────────────────────────
# MOCK (DRY-RUN) ENGINE  – used when ParaView is not installed
# ─────────────────────────────────────────────────────────────────────────────

class MockPipeline(ParaViewPipeline):
    """Simulates the pipeline without ParaView to validate config."""

    def connect(self):    logger.info("[MOCK] Connect")
    def disconnect(self): logger.info("[MOCK] Disconnect")

    def load_dataset(self, ds_cfg):
        logger.info("[MOCK] Load dataset: %s", ds_cfg["id"])
        self._dataset_label = ds_cfg.get("label", ds_cfg["id"]).lower().replace(" ","_")
        self.sources[ds_cfg["id"]] = object()

    def apply_filter(self, filt_cfg):
        logger.info("[MOCK] Apply filter: %s → %s", filt_cfg["type"], filt_cfg["id"])
        self.sources[filt_cfg["id"]] = object()

    def setup_view(self, view_cfg):
        logger.info("[MOCK] Setup view: %s  bg=%s",
                    view_cfg["id"], view_cfg.get("background"))
        if view_cfg.get("background2"):
            logger.info("[MOCK]   gradient background2=%s", view_cfg["background2"])
        self.views[view_cfg["id"]] = object()

    def save_screenshot(self, ss_cfg):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename  = ss_cfg["filename"].format(
            dataset=self._dataset_label, timestamp=timestamp, view=ss_cfg["view_id"]
        )
        out_path  = str(self.output_dir / filename)
        cam_info  = f"  cam={ss_cfg['camera']}" if ss_cfg.get("camera") else ""
        logger.info("[MOCK] Screenshot → %s  (resolution %s)%s",
                    out_path, ss_cfg.get("resolution"), cam_info)
        self._render_manifest.append({
            "file":       out_path,
            "dataset":    self._dataset_label,
            "view":       ss_cfg["view_id"],
            "resolution": ss_cfg.get("resolution"),
            "timestamp":  timestamp,
        })
        return out_path

    def save_animation(self, anim_cfg, output_cfg):
        if anim_cfg.get("enabled", False):
            logger.info("[MOCK] Animation → renders/animation_%s.%s",
                        self._dataset_label, anim_cfg.get("output_format", "mp4"))

    def _render_all_views(self):
        logger.debug("[MOCK] RenderAllViews")

    def _delete_proxy(self, proxy):
        pass  # nothing to delete in mock mode

    def _show_scalar_bar(self, array_name, view, rep_cfg):
        logger.info("[MOCK] Scalar bar → '%s' (orientation=%s)",
                    array_name, rep_cfg.get("scalar_bar_orientation", "Vertical"))

    def cleanup(self):
        self.sources.clear()
        self.views.clear()

    def _write_manifest(self):
        import json
        manifest_path = self.output_dir / "render_manifest.json"
        payload = {
            "pipeline":  self.config["pipeline"]["name"],
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "output_dir": str(self.output_dir),
            "renders":   self._render_manifest,
            "dry_run":   True,
        }
        with open(manifest_path, "w") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("[MOCK] Manifest → %s", manifest_path)


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def build_arg_parser():
    p = argparse.ArgumentParser(
        description="ParaView Automated Rendering Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  pvpython render_pipeline.py
  pvpython render_pipeline.py --config my_scene.yaml
  pvpython render_pipeline.py --config my_scene.yaml --dry-run
  pvpython render_pipeline.py --datasets /data/sim_*.vtu --output renders/
  pvpython render_pipeline.py --datasets /data/sim.vtu --preset "Rainbow Desaturated"
  pvpython render_pipeline.py --datasets /data/sim.vtu --colorby Pressure --camera iso
        """,
    )
    p.add_argument("--config",         metavar="FILE",   help="YAML config file (optional)")
    p.add_argument("--datasets",        metavar="GLOB",   nargs="+", help="Override dataset paths")
    p.add_argument("--output",          metavar="DIR",    help="Override output directory")
    p.add_argument("--resolution",      metavar="WxH",   help="Override screenshot resolution, e.g. 1920x1080")
    p.add_argument("--animate",         action="store_true", help="Enable animation output")
    p.add_argument("--dry-run",         action="store_true", help="Validate config without rendering")
    p.add_argument("--verbose",         action="store_true", help="Debug-level logging")
    p.add_argument("--preset",          metavar="NAME",  help="Override colormap preset for all arrays")
    p.add_argument("--colorby",         metavar="ARRAY", help="Override colorby array name for all representations")
    p.add_argument("--camera",          metavar="ANGLE",
                   choices=["front","back","top","bottom","left","right","iso"],
                   help="Override camera angle for all screenshots")
    p.add_argument("--no-scalar-bar",   action="store_true", help="Suppress scalar bars globally")
    return p


def apply_cli_overrides(config: dict, args) -> dict:
    """Patch config with command-line overrides."""
    if args.output:
        config["outputs"]["directory"] = args.output

    if args.resolution:
        w, h = args.resolution.lower().split("x")
        for ss in config["outputs"].get("screenshots", []):
            ss["resolution"] = [int(w), int(h)]

    if args.animate:
        config["animation"]["enabled"] = True

    if args.datasets:
        config["datasets"] = [
            {"id": f"cli_ds_{i}", "type": "file", "path": p, "label": Path(p).stem}
            for i, p in enumerate(args.datasets)
        ]
        # Point all filters to the first CLI dataset
        for filt in config.get("filters", []):
            filt["input"] = "cli_ds_0"

    # Colormap preset override
    if getattr(args, "preset", None):
        for cm in config.get("colormaps", {}).values():
            cm["preset"] = args.preset

    # Colorby array override for all representations in all views
    if getattr(args, "colorby", None):
        for view in config.get("views", []):
            for rep in view.get("representations", []):
                rep["colorby"] = ["POINTS", args.colorby]

    # Camera angle override for all screenshots
    if getattr(args, "camera", None):
        for ss in config["outputs"].get("screenshots", []):
            ss["camera"] = {"preset": args.camera, "distance": 250}

    # Suppress scalar bars globally
    if getattr(args, "no_scalar_bar", False):
        for view in config.get("views", []):
            for rep in view.get("representations", []):
                rep["show_scalar_bar"] = False

    return config


def main():
    parser = build_arg_parser()
    # pvpython passes extra args; ignore unknown
    args, _ = parser.parse_known_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    config = load_config(args.config)
    config = apply_cli_overrides(config, args)

    log_file = Path(config["outputs"]["directory"]) / config["pipeline"].get("log_file", "pipeline.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_file_logging(log_file)

    use_mock = args.dry_run or not PARAVIEW_AVAILABLE
    PipelineClass = MockPipeline if use_mock else ParaViewPipeline

    if use_mock:
        logger.info("Running in DRY-RUN / MOCK mode — no actual rendering.")

    pipeline = PipelineClass(config)
    pipeline.run()


if __name__ == "__main__":
    main()
