"""
test_pipeline.py
================
Unit + integration tests for the pipeline (runs with plain Python / pytest —
does NOT require pvpython because all ParaView calls go through MockPipeline).

Run:  pytest test_pipeline.py -v
  or: python test_pipeline.py

Covers
------
* deep_merge / config loading / CLI overrides
* MockPipeline end-to-end runs
* Gradient background, scalar bar, camera presets (new features)
* JSON render manifest creation
* --preset / --colorby / --camera / --no-scalar-bar CLI overrides
* Edge cases (bad filter, missing input)
"""

import json
import os
import sys
import time
import unittest
from pathlib import Path
import tempfile

# Make the pipeline importable
sys.path.insert(0, str(Path(__file__).parent))

from render_pipeline import (
    load_config,
    deep_merge,
    apply_cli_overrides,
    MockPipeline,
    DEFAULT_CONFIG,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_temp_yaml(content: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(content)
    return path


class FakeArgs:
    """Simulate argparse.Namespace."""
    output = None
    resolution = None
    animate = False
    datasets = None
    preset = None
    colorby = None
    camera = None
    no_scalar_bar = False


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDeepMerge(unittest.TestCase):
    def test_top_level_override(self):
        r = deep_merge({"a": 1, "b": 2}, {"b": 99})
        self.assertEqual(r["b"], 99)
        self.assertEqual(r["a"], 1)

    def test_nested_merge(self):
        r = deep_merge({"x": {"a": 1, "b": 2}}, {"x": {"b": 999}})
        self.assertEqual(r["x"]["b"], 999)
        self.assertEqual(r["x"]["a"], 1)

    def test_new_key(self):
        r = deep_merge({"a": 1}, {"z": 42})
        self.assertIn("z", r)


class TestConfigLoader(unittest.TestCase):
    def test_defaults_when_no_file(self):
        cfg = load_config(None)
        self.assertIn("pipeline", cfg)
        self.assertIn("datasets", cfg)
        self.assertIn("outputs", cfg)

    def test_load_valid_yaml(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        content = "pipeline:\n  name: TestRender\n"
        path = make_temp_yaml(content)
        cfg = load_config(path)
        self.assertEqual(cfg["pipeline"]["name"], "TestRender")
        os.unlink(path)

    def test_missing_file_uses_defaults(self):
        cfg = load_config("/nonexistent/path/config.yaml")
        self.assertEqual(cfg["pipeline"]["name"], DEFAULT_CONFIG["pipeline"]["name"])


class TestCLIOverrides(unittest.TestCase):
    def test_output_override(self):
        args = FakeArgs()
        args.output = "/tmp/myoutput"
        cfg = load_config(None)
        cfg = apply_cli_overrides(cfg, args)
        self.assertEqual(cfg["outputs"]["directory"], "/tmp/myoutput")

    def test_resolution_override(self):
        args = FakeArgs()
        args.resolution = "3840x2160"
        cfg = load_config(None)
        cfg = apply_cli_overrides(cfg, args)
        for ss in cfg["outputs"]["screenshots"]:
            self.assertEqual(ss["resolution"], [3840, 2160])

    def test_animate_override(self):
        args = FakeArgs()
        args.animate = True
        cfg = load_config(None)
        cfg = apply_cli_overrides(cfg, args)
        self.assertTrue(cfg["animation"]["enabled"])

    def test_datasets_cli_override(self):
        args = FakeArgs()
        args.datasets = ["data/a.vtu", "data/b.vtu"]
        cfg = load_config(None)
        cfg = apply_cli_overrides(cfg, args)
        self.assertEqual(len(cfg["datasets"]), 2)
        self.assertEqual(cfg["datasets"][0]["type"], "file")


class TestMockPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.config  = load_config(None)
        self.config["outputs"]["directory"] = self.tmp_dir

    def test_full_run_builtin(self):
        """End-to-end mock run with default (Wavelet) builtin dataset."""
        pipeline = MockPipeline(self.config)
        pipeline.run()   # Should complete without exception

    def test_output_dir_created(self):
        new_dir = os.path.join(self.tmp_dir, "sub", "renders")
        self.config["outputs"]["directory"] = new_dir
        pipeline = MockPipeline(self.config)
        pipeline.run()
        self.assertTrue(os.path.isdir(new_dir))

    def test_screenshot_filename_formatting(self):
        pipeline = MockPipeline(self.config)
        pipeline._dataset_label = "wavelet_demo"
        ss_cfg = {
            "view_id":   "view_main",
            "filename":  "render_{dataset}_{timestamp}.png",
            "resolution": [1920, 1080],
        }
        # Load a fake view
        pipeline.views["view_main"] = object()
        path = pipeline.save_screenshot(ss_cfg)
        self.assertIsNotNone(path)
        self.assertIn("wavelet_demo", path)
        self.assertTrue(path.endswith(".png"))

    def test_multiple_datasets(self):
        cfg = load_config(None)
        cfg["outputs"]["directory"] = self.tmp_dir
        cfg["datasets"] = [
            {"id": "ds_w", "type": "builtin", "source": "Wavelet", "label": "W"},
            {"id": "ds_s", "type": "builtin", "source": "Sphere",  "label": "S"},
        ]
        # Make both datasets' filters valid
        cfg["filters"] = [
            {"id": "c1", "input": "ds_w", "type": "Contour",
             "params": {"Isosurfaces": [150.0], "ContourBy": ["POINTS", "RTData"]}},
        ]
        pipeline = MockPipeline(cfg)
        pipeline.run()

    def test_animation_skipped_when_disabled(self):
        pipeline = MockPipeline(self.config)
        pipeline._dataset_label = "test"
        pipeline.save_animation({"enabled": False}, {})   # Should not raise

    def test_cleanup(self):
        pipeline = MockPipeline(self.config)
        pipeline.sources["fake"] = object()
        pipeline.cleanup()
        self.assertEqual(len(pipeline.sources), 0)


class TestEdgeCases(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def test_unknown_filter_type(self):
        cfg = load_config(None)
        cfg["outputs"]["directory"] = self.tmp_dir
        cfg["filters"] = [
            {"id": "bad", "input": "ds_wavelet", "type": "NonExistentFilter", "params": {}}
        ]
        pipeline = MockPipeline(cfg)
        # Should log an error but NOT crash the entire run
        pipeline.run()

    def test_missing_filter_input(self):
        cfg = load_config(None)
        cfg["outputs"]["directory"] = self.tmp_dir
        cfg["filters"] = [
            {"id": "orphan", "input": "does_not_exist", "type": "Contour", "params": {}}
        ]
        pipeline = MockPipeline(cfg)
        pipeline.run()



# ── NEW: gradient background / scalar bar / camera presets ─────────────────────

class TestGradientBackground(unittest.TestCase):
    """setup_view should log gradient background when background2 is set."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.config  = load_config(None)
        self.config["outputs"]["directory"] = self.tmp_dir

    def test_gradient_background_accepted(self):
        """MockPipeline should not raise when background2 is present."""
        self.config["views"][0]["background2"] = [0.2, 0.3, 0.5]
        pipeline = MockPipeline(self.config)
        pipeline.run()   # must not raise

    def test_no_gradient_by_default(self):
        """Default config has no background2 key."""
        fresh_cfg = load_config(None)   # fresh copy independent of setUp mutations
        view = fresh_cfg["views"][0]
        self.assertNotIn("background2", view)


class TestScalarBar(unittest.TestCase):
    """_show_scalar_bar should be invocable on MockPipeline without error."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.config  = load_config(None)
        self.config["outputs"]["directory"] = self.tmp_dir

    def test_scalar_bar_mock_call(self):
        """Calling _show_scalar_bar should not raise."""
        pipeline = MockPipeline(self.config)
        rep_cfg = {
            "scalar_bar_orientation": "Horizontal",
            "scalar_bar_title": "RTData",
        }
        pipeline._show_scalar_bar("RTData", object(), rep_cfg)

    def test_show_scalar_bar_flag_in_config(self):
        """show_scalar_bar flag should be readable from config without crashing."""
        self.config["views"][0]["representations"][0]["show_scalar_bar"] = True
        pipeline = MockPipeline(self.config)
        pipeline.run()


class TestCameraPresets(unittest.TestCase):
    """_CAMERA_PRESETS must contain expected keys and valid vector shapes."""

    def test_all_preset_keys_exist(self):
        presets = MockPipeline._CAMERA_PRESETS
        for key in ("front", "back", "top", "bottom", "left", "right", "iso"):
            self.assertIn(key, presets)

    def test_preset_vectors_are_length_3(self):
        for name, cam in MockPipeline._CAMERA_PRESETS.items():
            for field in ("position", "focal_point", "view_up"):
                self.assertEqual(
                    len(cam[field]), 3,
                    f"{name}.{field} should have 3 components",
                )


class TestNewCLIOverrides(unittest.TestCase):
    """--preset / --colorby / --camera / --no-scalar-bar overrides."""

    def _cfg(self):
        cfg = load_config(None)
        cfg["outputs"]["directory"] = tempfile.mkdtemp()
        cfg["colormaps"] = {
            "RTData": {"preset": "Cool to Warm", "log_scale": False, "range": "auto"}
        }
        cfg["views"][0]["representations"] = [
            {"source_id": "contour_01", "colorby": ["POINTS", "RTData"],
             "opacity": 1.0, "show_scalar_bar": True}
        ]
        return cfg

    def test_preset_override(self):
        args = FakeArgs()
        args.preset = "Viridis (matplotlib)"
        cfg = apply_cli_overrides(self._cfg(), args)
        for cm in cfg["colormaps"].values():
            self.assertEqual(cm["preset"], "Viridis (matplotlib)")

    def test_colorby_override(self):
        args = FakeArgs()
        args.colorby = "Pressure"
        cfg = apply_cli_overrides(self._cfg(), args)
        for view in cfg["views"]:
            for rep in view["representations"]:
                self.assertEqual(rep["colorby"], ["POINTS", "Pressure"])

    def test_camera_override_adds_to_screenshots(self):
        args = FakeArgs()
        args.camera = "iso"
        cfg = apply_cli_overrides(self._cfg(), args)
        for ss in cfg["outputs"]["screenshots"]:
            self.assertIn("camera", ss)
            self.assertEqual(ss["camera"]["preset"], "iso")

    def test_no_scalar_bar_override(self):
        args = FakeArgs()
        args.no_scalar_bar = True
        cfg = apply_cli_overrides(self._cfg(), args)
        for view in cfg["views"]:
            for rep in view["representations"]:
                self.assertFalse(rep.get("show_scalar_bar", True))


class TestRenderManifest(unittest.TestCase):
    """Ensure _write_manifest produces valid JSON after a mock run."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def test_manifest_written(self):
        cfg = load_config(None)
        cfg["outputs"]["directory"] = self.tmp_dir
        MockPipeline(cfg).run()
        self.assertTrue((Path(self.tmp_dir) / "render_manifest.json").exists())

    def test_manifest_is_valid_json(self):
        cfg = load_config(None)
        cfg["outputs"]["directory"] = self.tmp_dir
        MockPipeline(cfg).run()
        with open(Path(self.tmp_dir) / "render_manifest.json") as fh:
            data = json.load(fh)
        self.assertIn("pipeline", data)
        self.assertIn("renders", data)
        self.assertTrue(data.get("dry_run"))

    def test_manifest_lists_screenshots(self):
        cfg = load_config(None)
        cfg["outputs"]["directory"] = self.tmp_dir
        MockPipeline(cfg).run()
        with open(Path(self.tmp_dir) / "render_manifest.json") as fh:
            data = json.load(fh)
        renders = data["renders"]
        self.assertGreater(len(renders), 0)
        for r in renders:
            self.assertIn("file", r)
            self.assertIn("dataset", r)
            self.assertIn("timestamp", r)


# ── Standalone runner ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = loader.loadTestsFromModule(sys.modules[__name__])
    runner  = unittest.TextTestRunner(verbosity=2)
    result  = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
