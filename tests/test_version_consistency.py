"""Check the public version labels before a release is prepared."""

from pathlib import Path
import re
import json

from optical_lens_simulator.io_utils import IOUtils

from optical_lens_simulator import __version__


ROOT = Path(__file__).resolve().parents[1]


def test_public_version_labels_match_package():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    setup = (ROOT / "setup.py").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    package_readme = (ROOT / "optical_lens_simulator" / "README.md").read_text(encoding="utf-8")
    main = (ROOT / "optical_lens_simulator" / "main.py").read_text(encoding="utf-8")
    ui = (ROOT / "optical_lens_simulator" / "app_streamlit.py").read_text(encoding="utf-8")
    packet = (ROOT / "optical_lens_simulator" / "packet_animation.py").read_text(encoding="utf-8")
    packet_js = (ROOT / "optical_lens_simulator" / "assets" / "packet_view.js").read_text(encoding="utf-8")

    assert re.search(r'^version = "' + re.escape(__version__) + r'"$', pyproject, re.M)
    assert 'version="' + __version__ + '"' in setup
    assert f"### v{__version__} (Current)" in readme
    assert f"### v{__version__} (Current)" in package_readme
    assert 'from optical_lens_simulator import __version__' in main
    assert 'La Optica v{__version__}' in ui
    assert 'app_version=__version__' in packet
    assert 'app_version: DATA.app_version' in packet_js


def test_saved_design_json_carries_app_version(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = IOUtils.save_design_json({"lens_type": "biconvex"}, "design.json")
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    assert record["app_version"] == __version__
