"""Regression checks for the existing Streamlit and offline viewer behavior."""

from pathlib import Path
import ast
import hashlib
import json
import os
import shutil
import subprocess
import pytest
from datetime import datetime
from uuid import uuid4

from optical_lens_simulator import __version__


ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "optical_lens_simulator" / "app_streamlit.py").read_text(encoding="utf-8")
VIEWER = ROOT / "paylasim" / "kaynak" / "goruntuleyici.js"


def test_f10_uploaded_design_is_fingerprinted_once():
    assert "loaded_design_fingerprint" in APP
    assert "validate_design_upload" in APP
    tree = ast.parse(APP)
    wanted = [node for node in tree.body if
              (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in
               {"DEFAULT_DESIGN", "DESIGN_UNITS", "DESIGN_SCHEMA_VERSION"} for target in node.targets)) or
              (isinstance(node, ast.FunctionDef) and node.name in {"validate_design_upload", "load_design_once"})]
    namespace = {"json": json, "hashlib": hashlib, "__version__": __version__}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(ROOT / "optical_lens_simulator" / "app_streamlit.py"), "exec"), namespace)
    record = {**namespace["DEFAULT_DESIGN"], "packet_step_mm": 1.0,
              "schema_version": 1, "app_version": __version__, "units": namespace["DESIGN_UNITS"]}
    raw = json.dumps(record).encode()
    state = {}
    assert namespace["load_design_once"](raw, state)
    state["design_seed"]["diopter"] = 3.0
    assert not namespace["load_design_once"](raw, state)
    assert state["design_seed"]["diopter"] == 3.0
    older = dict(record, app_version="0.0.1-older")
    assert namespace["validate_design_upload"](json.dumps(older).encode())["diopter"] == record["diopter"]
    missing_units = dict(record)
    missing_units.pop("units")
    with pytest.raises(ValueError, match="units"):
        namespace["validate_design_upload"](json.dumps(missing_units).encode())
    for change, message in [({"schema_version": 99}, "schema_version"),
                            ({"units": {"distance": "m"}}, "units"),
                            ({"unknown_field": 1}, "Unknown"),
                            ({"diopter": None}, None)]:
        bad = dict(record)
        bad.update(change)
        if message is None:
            bad.pop("diopter")
            message = "Missing"
        with pytest.raises(ValueError, match=message):
            namespace["validate_design_upload"](json.dumps(bad).encode())
    assert state["design_seed"]["diopter"] == 3.0


def test_f11_exports_use_atomic_unique_project_folder():
    assert "uuid4" in APP
    assert "PROJECT_ROOT" in APP
    assert "os.replace(staging_dir, final_dir)" in APP
    assert "shutil.rmtree(staging_dir" in APP
    tree = ast.parse(APP)
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "export_bundle")
    class Frame:
        def __init__(self, *args, **kwargs):
            pass
        def to_csv(self, path, **kwargs):
            Path(path).write_text("csv", encoding="utf-8")
        def write_html(self, path):
            Path(path).write_text("html", encoding="utf-8")
        def savefig(self, path, **kwargs):
            Path(path).write_bytes(b"png")
    def image(*args, **kwargs):
        Path(args[-1]).write_bytes(b"png")
    class Session:
        session_state = {}
    namespace = dict(os=os, shutil=shutil, datetime=datetime, uuid4=uuid4, json=json,
                     __version__=__version__, pd=type("PD", (), {"DataFrame": Frame}),
                     compute_spot_statistics=lambda *a, **k: {}, plot_density_heatmap=lambda *a, **k: Frame(),
                     plot_hexbin_map=lambda *a, **k: Frame(), plot_spot_2d_histogram=lambda *a, **k: Frame(),
                     render_density_png=image, render_rgb_density_png=image, render_focus_png=image,
                     render_ray_fan_png=image, render_aspheric_profile_png=image,
                     render_aspheric_comparison_png=image, LENS_CATALOG={}, st=Session())
    exec(compile(ast.Module(body=[node], type_ignores=[]), "app_streamlit.py", "exec"), namespace)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        namespace["PROJECT_ROOT"] = Path(directory)
        results = {"summary_table": {}, "spot_diagram": {"spots": []}}
        design = {"spot_units": "mm"}
        first = namespace["export_bundle"](results, design, Frame())
        second = namespace["export_bundle"](results, design, Frame())
        assert Path(first[0]).is_absolute() and all(Path(p).exists() for p in first)
        assert Path(first[0]).parents[1] != Path(second[0]).parents[1]
        assert not list((Path(directory) / "results").glob(".pending_*"))
        class Broken(Frame):
            def write_html(self, path):
                raise RuntimeError("write failed")
        with pytest.raises(RuntimeError, match="write failed"):
            namespace["export_bundle"](results, design, Broken())
        assert len(list((Path(directory) / "results").iterdir())) == 2


def test_f3_white_light_warning_is_visible():
    assert 'White light (experimental)' in APP
    assert 'wavelengths use separate screen positions' in APP


def test_f8_tab_uses_spot_statistic_names():
    assert '"Spot statistics"' in APP
    for key in ("spot_centroid_offset_mm", "spot_elongation_mm", "spot_halo_width_mm",
                "spot_radius_variance_mm2", "spot_decenter_ratio"):
        assert key in APP


@pytest.mark.skipif(shutil.which("node") is None or not VIEWER.exists(),
                    reason="needs node and the offline viewer source")
def test_f12_viewer_rejects_wrong_schema_and_units():
    script = r"""
const fs = require('fs');
const vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8').split('function number(value)')[0];
const normalize = vm.runInNewContext(source + '\nnormalize');
const base = {schema_version: 1, context: {units: {position:'mm', time:'ps', wavelength:'nm'}}, rows:[{p:[0,0,0]}]};
for (const mutation of [p => p.schema_version = 99, p => p.context.units.position = 'm', p => delete p.context.units]) {
  const value = structuredClone(base); mutation(value);
  let rejected = false;
  try { normalize(value); } catch (_) { rejected = true; }
  if (!rejected) process.exit(1);
}
"""
    result = subprocess.run(["node", "-e", script, str(VIEWER)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
