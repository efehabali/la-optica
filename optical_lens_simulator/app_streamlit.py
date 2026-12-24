"""
Modern Streamlit dashboard for the Optical Lens Simulator.
"""

import json
import hashlib
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg", force=True)
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from optical_lens_simulator import __version__
    from optical_lens_simulator.config import (
        BEGINNER_COATINGS,
        COATINGS,
        LENS_TYPES,
        LIGHT_COLORS,
        MATERIALS,
        MEDIUMS,
        POLARIZATION_TYPES,
        diopter_to_focal_length,
    )
    from optical_lens_simulator.density_analysis import (
        COLORMAPS,
        compute_density_map,
        compute_rgb_density_map,
        compute_spot_statistics,
        plot_density_heatmap,
        plot_hexbin_map,
        plot_rgb_density,
    )
    from optical_lens_simulator.aspheric import aspheric_sag, coefficients_from_strength
    from optical_lens_simulator.lens_catalog import LENS_CATALOG, catalog_options, catalog_to_design
    from optical_lens_simulator.lens import create_lens_from_diopter
    from optical_lens_simulator.simulation import OpticalSimulation, SimulationInput
    from optical_lens_simulator.packet_engine import ENGINE_VERSION
    from optical_lens_simulator.packet_animation import render_document
    from optical_lens_simulator.spot_analysis import (
        plot_spot_2d_histogram,
        plot_spot_density_map,
        plot_spot_diagram,
        plot_spot_hexbin,
    )
    from optical_lens_simulator.visualization_2d import Visualization2D
    from optical_lens_simulator.visualization_3d import Visualization3D
except ImportError:  # pragma: no cover - direct streamlit script fallback
    from __init__ import __version__
    from config import (
        BEGINNER_COATINGS,
        COATINGS,
        LENS_TYPES,
        LIGHT_COLORS,
        MATERIALS,
        MEDIUMS,
        POLARIZATION_TYPES,
        diopter_to_focal_length,
    )
    from density_analysis import (
        COLORMAPS,
        compute_density_map,
        compute_rgb_density_map,
        compute_spot_statistics,
        plot_density_heatmap,
        plot_hexbin_map,
        plot_rgb_density,
    )
    from aspheric import aspheric_sag, coefficients_from_strength
    from lens_catalog import LENS_CATALOG, catalog_options, catalog_to_design
    from lens import create_lens_from_diopter
    from simulation import OpticalSimulation, SimulationInput
    from packet_engine import ENGINE_VERSION
    from packet_animation import render_document
    from spot_analysis import (
        plot_spot_2d_histogram,
        plot_spot_density_map,
        plot_spot_diagram,
        plot_spot_hexbin,
    )
    from visualization_2d import Visualization2D
    from visualization_3d import Visualization3D


st.set_page_config(
    layout="wide",
    page_title="Optical Lens Simulator",
    page_icon="OLS",
    initial_sidebar_state="expanded",
)


PLOTLY_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToAdd": [
        "orbitRotation",
        "tableRotation",
        "resetCameraDefault3d",
        "resetCameraLastSave3d",
    ],
    "toImageButtonOptions": {"format": "png", "filename": "optical_lens_scene"},
}


DEFAULT_DESIGN = {
    "lens_type": "biconvex",
    "diopter": 2.0,
    "material": "BK7",
    "medium": "air",
    "coating": "uncoated",
    "wavelength_nm": 532,
    "incident_angle_deg": 0,
    "ray_count": 25,
    "ray_count_calc": 10000,
    "ray_count_display": 301,
    "ray_opacity": 0.82,
    "ray_line_width": 3.0,
    "design_mode": "Manual Design",
    "catalog_lens": "generic_biconvex_25mm_100mm",
    "unlock_catalog_parameters": False,
    "is_aspheric": False,
    "use_advanced_aspheric_ray_tracing": False,
    "aspheric_strength": "Medium",
    "conic_constant_k1": 0.0,
    "conic_constant_k2": 0.0,
    "A4_1": 0.0,
    "A6_1": 0.0,
    "A8_1": 0.0,
    "A10_1": 0.0,
    "A4_2": 0.0,
    "A6_2": 0.0,
    "A8_2": 0.0,
    "A10_2": 0.0,
    "sampling_method": "polar_ring",
    "high_accuracy_mode": False,
    "focus_method": "minimum RMS focus",
    "spot_units": "mm",
    "beam_width_mm": 16.0,
    "beam_radius_mm": 8.0,
    "intensity": 1.0,
    "polarization": "unpolarized",
    "diameter_mm": 25.0,
    "center_thickness_mm": 6.0,
    "edge_thickness_mm": 2.0,
    "radius1_mm": 40.0,
    "radius2_mm": 40.0,
    "light_color": "green",
    "auto_place_screen_at_focus": True,
    "screen_position_mm": None,
    "screen_width_mm": 40.0,
    "screen_height_mm": 40.0,
    "auto_screen_size": True,
    "coating_parameters": {},
    "density_colormap": "viridis",
    "density_smoothing": 0.8,
    "density_opacity": 0.95,
    "density_log_scale": False,
    "density_contour_lines": False,
    "density_hexbin_size": 80,
    "density_histogram_bins": 300,
    "density_dtype": "float64",
    "spot_plot_type": "Density Heatmap",
    "focus_best_criterion": "minimum RMS",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESIGN_UNITS = {"distance": "mm", "wavelength": "nm", "angle": "deg"}
DESIGN_SCHEMA_VERSION = 1


def validate_design_upload(raw: bytes) -> dict:
    """Reject incompatible design files before they reach Streamlit widgets."""
    try:
        record = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("The design file must contain valid UTF-8 JSON.") from exc
    if not isinstance(record, dict):
        raise ValueError("The design file must be a JSON object.")
    if record.get("schema_version") != DESIGN_SCHEMA_VERSION:
        raise ValueError(f"Unsupported design schema_version; expected {DESIGN_SCHEMA_VERSION}. Save a new design with this version of La Optica.")
    # app_version is informational only; schema_version is the compatibility gate.
    if record.get("units") != DESIGN_UNITS:
        raise ValueError("Unsupported or missing units; expected distance=mm, wavelength=nm, angle=deg.")
    fields = set(DEFAULT_DESIGN) | {"packet_step_mm"}
    metadata = {"schema_version", "app_version", "units"}
    missing = sorted(fields - record.keys())
    unknown = sorted(record.keys() - fields - metadata)
    if missing:
        raise ValueError("Missing design fields: " + ", ".join(missing))
    if unknown:
        raise ValueError("Unknown design fields: " + ", ".join(unknown))
    return {key: record[key] for key in fields}


def load_design_once(raw: bytes, state) -> bool:
    """Apply each file content once; leave later widget edits intact."""
    fingerprint = hashlib.sha256(raw).hexdigest()
    if state.get("loaded_design_fingerprint") == fingerprint:
        return False
    design = validate_design_upload(raw)
    state["design_seed"] = design
    state["simulation_results"] = None
    state["loaded_design_fingerprint"] = fingerprint
    return True


def inject_styles():
    st.markdown(
        """
        <style>
        :root {
            --ols-panel: color-mix(in srgb, currentColor 5%, transparent);
            --ols-border: color-mix(in srgb, currentColor 18%, transparent);
            --ols-accent: #5bc0eb;
            --ols-good: #56d364;
            --ols-warn: #f2cc60;
        }
        .block-container { padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1540px; }
        [data-testid="stSidebar"] { border-right: 1px solid var(--ols-border); }
        .ols-header {
            border: 1px solid var(--ols-border);
            border-radius: 14px;
            padding: 18px 20px;
            background: linear-gradient(135deg, rgba(91,192,235,0.16), color-mix(in srgb, currentColor 4.5%, transparent));
            margin-bottom: 14px;
        }
        .ols-title { font-size: 2.0rem; font-weight: 780; letter-spacing: 0.2px; margin-bottom: 2px; }
        .ols-subtitle { color: var(--text-color, inherit); font-size: 0.98rem; }
        .ols-badge {
            display: inline-block;
            border: 1px solid var(--ols-border);
            background: rgba(91,192,235,0.10);
            border-radius: 999px;
            padding: 4px 10px;
            margin-right: 6px;
            margin-top: 10px;
            font-size: 0.82rem;
        }
        .ols-status {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 14px;
        }
        .ols-card {
            border: 1px solid var(--ols-border);
            border-radius: 12px;
            padding: 12px 14px;
            background: var(--ols-panel);
        }
        .ols-card-label { color: var(--text-color, inherit); font-size: 0.78rem; margin-bottom: 4px; }
        .ols-card-value { font-weight: 730; font-size: 1.05rem; }
        .ols-note {
            border-left: 3px solid var(--ols-accent);
            padding: 8px 10px;
            background: rgba(91,192,235,0.08);
            border-radius: 8px;
            color: var(--text-color, inherit);
            margin-bottom: 10px;
        }
        div[data-testid="stMetric"] {
            border: 1px solid var(--ols-border);
            border-radius: 12px;
            padding: 10px 12px;
            background: var(--ols-panel);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def badge(text: str):
    return f"<span class='ols-badge'>{text}</span>"


def header(design, results):
    spot = results.get("spot_diagram", {}) if results else {}
    screen = results.get("screen", {}) if results else {}
    badges = "".join(
        [
            badge(design["lens_type"].replace("_", " ").title()),
            badge(f"{design['wavelength_nm']} nm"),
            badge(f"{design['ray_count_calc']} calc rays"),
            badge(f"{design['ray_count_display']} display rays"),
            badge("High Accuracy" if design.get("high_accuracy_mode") else "Fast Mode"),
        ]
    )
    st.markdown(
        f"""
        <div class="ols-header">
            <div class="ols-title">Optical Lens Simulator</div>
            <div class="ols-subtitle">3D Ray Tracing & Spot Analysis</div>
            <div>{badges}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if results:
        status_cards(
            [
                ("Focus method", screen.get("focus_method_used", "-")),
                ("Screen position", f"{screen.get('screen_position_mm', 0):.3f} mm"),
                ("RMS spot radius", f"{spot.get('spot_rms_radius_mm', 0):.5f} mm"),
                ("Calc / Display rays", f"{design['ray_count_calc']} / {design['ray_count_display']}"),
            ]
        )


def status_cards(items):
    html = "<div class='ols-status'>"
    for label, value in items:
        html += f"<div class='ols-card'><div class='ols-card-label'>{label}</div><div class='ols-card-value'>{value}</div></div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def simulation_payload(design: dict) -> dict:
    """Keep UI-only fields out of SimulationInput."""
    allowed = set(SimulationInput.__dataclass_fields__.keys())
    return {key: value for key, value in design.items() if key in allowed}


@st.cache_data(show_spinner=False)
def run_cached_simulation(design_json: str, engine_version: str = ENGINE_VERSION):
    design = json.loads(design_json)
    if design.get("light_color") == "white":
        combined = None
        all_paths = []
        all_markers = {"surface1": [], "surface2": [], "tir": []}
        all_spots = []
        per_wavelength = {}
        miss_count = 0
        for wl in [650, 532, 405]:
            single = dict(design)
            single["wavelength_nm"] = wl
            result = OpticalSimulation(SimulationInput(**simulation_payload(single))).run_simulation()
            if combined is None:
                combined = result
            all_paths.extend(result.get("ray_paths", []))
            for key in all_markers:
                all_markers[key].extend(result.get("ray_markers", {}).get(key, []))
            spot = result.get("spot_diagram", {})
            per_wavelength[str(wl)] = {
                "focus_x_mm": result.get("screen", {}).get("best_focus_x_mm"),
                "rms_radius_mm": spot.get("spot_rms_radius_mm"),
                "EE80_mm": spot.get("EE80_mm"),
                "EE90_mm": spot.get("EE90_mm"),
            }
            all_spots.extend(spot.get("spots", []))
            miss_count += spot.get("number_of_rays_missing_screen", 0)

        combined["ray_paths"] = all_paths
        combined["ray_markers"] = all_markers
        combined["multi_wavelength_spot"] = per_wavelength
        if all_spots:
            pts = np.array([[s["x_mm"], s["y_mm"]] for s in all_spots], dtype=float)
            centroid = np.mean(pts, axis=0)
            radii = np.linalg.norm(pts - centroid, axis=1)
            combined["spot_diagram"].update(
                {
                    "spots": all_spots,
                    "spot_centroid_x_mm": float(centroid[0]),
                    "spot_centroid_y_mm": float(centroid[1]),
                    "spot_rms_radius_mm": float(np.sqrt(np.mean(radii ** 2))),
                    "spot_rms_diameter_mm": float(2 * np.sqrt(np.mean(radii ** 2))),
                    "spot_max_radius_mm": float(np.max(radii)),
                    "number_of_rays_hitting_screen": len(all_spots),
                    "number_of_rays_missing_screen": miss_count,
                    "warnings": [] if miss_count == 0 else [f"{miss_count} ray(s) missed the screen or were lost to TIR."],
                }
            )
        return combined
    return OpticalSimulation(SimulationInput(**simulation_payload(design))).run_simulation()


def run_simulation(design):
    design_json = json.dumps(design, sort_keys=True)
    if int(design.get("ray_count_calc", 0)) >= 100000:
        spinner_text = "Tracing 100,000 rays with high accuracy..."
    elif int(design.get("ray_count_calc", 0)) >= 50000:
        spinner_text = "Running Ultra Accuracy Ray Trace"
    elif design.get("high_accuracy_mode"):
        spinner_text = "Running high accuracy ray trace..."
    else:
        spinner_text = "Running ray trace..."
    with st.spinner(spinner_text):
        start = time.perf_counter()
        progress = st.progress(0, text=f"Tracing {int(design.get('ray_count_calc', 0)):,} rays...")
        progress.progress(15, text=f"Tracing {int(design.get('ray_count_calc', 0)):,} rays...")
        result = run_cached_simulation(design_json, ENGINE_VERSION)
        result.setdefault("performance", {})
        result["performance"]["ui_elapsed_s"] = float(time.perf_counter() - start)
        progress.progress(100, text="Ray trace complete")
        progress.empty()
        return result


def coating_parameter_controls(coating):
    info = COATINGS[coating]
    params = {}
    defaults = info.get("default_parameters", {})
    st.caption(info.get("description", ""))
    if info.get("category") == "surface":
        st.warning("This is mainly a surface-protection coating; optical effect is approximate.")
    if info.get("category") in ("filter", "eyewear"):
        if coating in ("bandpass_filter", "notch_filter"):
            params["center_wavelength_nm"] = st.slider("Center wavelength", 300, 1500, int(defaults.get("center_wavelength_nm", 550)))
            params["bandwidth_nm"] = st.slider("Bandwidth", 5, 500, int(defaults.get("bandwidth_nm", 80)))
        elif coating == "neutral_density_filter":
            params["optical_density"] = st.slider("Optical density", 0.0, 4.0, float(defaults.get("optical_density", 0.6)), step=0.1)
        else:
            params["cutoff_wavelength_nm"] = st.slider("Cutoff wavelength", 300, 1500, int(defaults.get("cutoff_wavelength_nm", 550)))
    elif coating == "custom_thin_film":
        params["coating_refractive_index"] = st.slider("Coating refractive index", 1.0, 3.0, float(defaults.get("coating_refractive_index", 1.38)), step=0.01)
        params["coating_thickness_nm"] = st.slider("Coating thickness", 1.0, 1000.0, float(defaults.get("coating_thickness_nm", 100.0)), step=1.0)
        params["layer_count"] = st.slider("Layer count", 1, 40, int(defaults.get("layer_count", 1)))
    elif coating == "multilayer_stack_custom":
        params["layers_json"] = st.text_area("Layer stack JSON", defaults.get("layers_json", "[]"), height=90)
    return params


def sidebar():
    st.sidebar.markdown("### Controls")
    st.sidebar.caption(f"La Optica v{__version__} · verification in progress")
    if st.sidebar.button("Reset to default lens", use_container_width=True):
        st.session_state.design_seed = DEFAULT_DESIGN.copy()
        st.session_state.simulation_results = None
        st.rerun()

    uploaded = st.sidebar.file_uploader("Load design", type=["json"], help="Load a saved design JSON.")
    if uploaded is not None:
        try:
            if load_design_once(uploaded.getvalue(), st.session_state):
                st.rerun()
        except ValueError as exc:
            st.sidebar.error(f"Could not load design: {exc}")

    seed = st.session_state.get("design_seed", DEFAULT_DESIGN)

    with st.sidebar.expander("Lens & Geometry", expanded=True):
        design_mode = st.selectbox("Design mode", ["Manual Design", "Catalog Lens"], index=0 if seed.get("design_mode", "Manual Design") == "Manual Design" else 1)
        catalog_lens = seed.get("catalog_lens", "generic_biconvex_25mm_100mm")
        unlock_catalog_parameters = False
        catalog_seed = {}
        if design_mode == "Catalog Lens":
            options = catalog_options()
            if catalog_lens not in options:
                catalog_lens = options[0]
            catalog_lens = st.selectbox(
                "Catalog lens",
                options,
                index=options.index(catalog_lens),
                format_func=lambda key: LENS_CATALOG[key]["display_name"],
            )
            catalog = LENS_CATALOG[catalog_lens]
            catalog_seed = catalog_to_design(catalog_lens)
            st.markdown(
                f"""
                <div class='ols-card'>
                    <div class='ols-card-label'>{catalog['manufacturer']} preset</div>
                    <div class='ols-card-value'>{catalog['display_name']}</div>
                    <div class='ols-card-label'>f={catalog['focal_length_mm']} mm | D={catalog['diameter_mm']} mm | {catalog['material']} | {catalog['coating']} | {catalog['lens_type']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            unlock_catalog_parameters = st.checkbox("Unlock catalog parameters", value=bool(seed.get("unlock_catalog_parameters", False)))
            if not unlock_catalog_parameters:
                seed = {**seed, **catalog_seed}
        lens_type = st.selectbox("Lens type", list(LENS_TYPES.keys()), index=list(LENS_TYPES.keys()).index(seed.get("lens_type", "biconvex")), format_func=lambda x: LENS_TYPES[x], disabled=(design_mode == "Catalog Lens" and not unlock_catalog_parameters))
        power_mode = st.radio("Power input", ["Diopter", "Focal Length (mm)"], horizontal=True)
        if power_mode == "Diopter":
            diopter = st.number_input("Target diopter", value=safe_float(seed.get("diopter", 2.0)), step=0.1, min_value=-50.0, max_value=50.0, disabled=(design_mode == "Catalog Lens" and not unlock_catalog_parameters))
            focal_length = diopter_to_focal_length(diopter)
        else:
            focal_length = st.number_input("Target focal length", value=float(catalog_seed.get("focal_length_mm", 500.0)), step=10.0, min_value=1.0, disabled=(design_mode == "Catalog Lens" and not unlock_catalog_parameters))
            diopter = 1000.0 / focal_length
        material = st.selectbox("Material", list(MATERIALS.keys()), index=list(MATERIALS.keys()).index(seed.get("material", "BK7")), format_func=lambda x: MATERIALS[x]["name"], disabled=(design_mode == "Catalog Lens" and not unlock_catalog_parameters))
        medium = st.selectbox("Medium", list(MEDIUMS.keys()), index=list(MEDIUMS.keys()).index(seed.get("medium", "air")), format_func=lambda x: MEDIUMS[x]["name"])
        disabled_catalog = design_mode == "Catalog Lens" and not unlock_catalog_parameters
        diameter_mm = st.slider("Diameter", 5.0, 100.0, safe_float(seed.get("diameter_mm", 25.0)), step=0.5, disabled=disabled_catalog)
        center_thickness_mm = st.slider("Center thickness", 0.5, 30.0, safe_float(seed.get("center_thickness_mm", 6.0)), step=0.1, disabled=disabled_catalog)
        edge_thickness_mm = safe_float(seed.get("edge_thickness_mm", 2.0))
        radius1_mm = st.slider("Radius 1", 0.0, 250.0, safe_float(seed.get("radius1_mm", 40.0)), step=1.0, disabled=disabled_catalog)
        radius2_mm = st.slider("Radius 2", 0.0, 250.0, safe_float(seed.get("radius2_mm", 40.0)), step=1.0, disabled=disabled_catalog)
        is_aspheric = lens_type.startswith("aspheric_")
        aspheric_strength = seed.get("aspheric_strength", "Medium")
        asp = coefficients_from_strength(aspheric_strength)
        conic_constant_k1 = safe_float(seed.get("conic_constant_k1", asp["k"]))
        conic_constant_k2 = safe_float(seed.get("conic_constant_k2", 0.0))
        A4_1 = safe_float(seed.get("A4_1", asp["A4"]))
        A6_1 = safe_float(seed.get("A6_1", asp["A6"]))
        A8_1 = safe_float(seed.get("A8_1", asp["A8"]))
        A10_1 = safe_float(seed.get("A10_1", asp["A10"]))
        A4_2 = safe_float(seed.get("A4_2", 0.0))
        A6_2 = safe_float(seed.get("A6_2", 0.0))
        A8_2 = safe_float(seed.get("A8_2", 0.0))
        A10_2 = safe_float(seed.get("A10_2", 0.0))
        use_advanced_aspheric_ray_tracing = False
        if is_aspheric:
            aspheric_strength = st.selectbox("Aspheric strength", ["Low", "Medium", "High"], index=["Low", "Medium", "High"].index(aspheric_strength if aspheric_strength in ["Low", "Medium", "High"] else "Medium"))
            asp = coefficients_from_strength(aspheric_strength)
            with st.expander("Aspheric Parameters", expanded=False):
                use_advanced_aspheric_ray_tracing = True
                st.caption("Asferik yüzey zaman adımlı motorla izlenir.")
                conic_constant_k1 = st.number_input("k1", value=safe_float(seed.get("conic_constant_k1", asp["k"])), format="%.8g")
                conic_constant_k2 = st.number_input("k2", value=safe_float(seed.get("conic_constant_k2", 0.0)), format="%.8g")
                A4_1 = st.number_input("A4_1", value=safe_float(seed.get("A4_1", asp["A4"])), format="%.8g")
                A6_1 = st.number_input("A6_1", value=safe_float(seed.get("A6_1", asp["A6"])), format="%.8g")
                A8_1 = st.number_input("A8_1", value=safe_float(seed.get("A8_1", asp["A8"])), format="%.8g")
                A10_1 = st.number_input("A10_1", value=safe_float(seed.get("A10_1", asp["A10"])), format="%.8g")
                A4_2 = st.number_input("A4_2", value=safe_float(seed.get("A4_2", 0.0)), format="%.8g")
                A6_2 = st.number_input("A6_2", value=safe_float(seed.get("A6_2", 0.0)), format="%.8g")
                A8_2 = st.number_input("A8_2", value=safe_float(seed.get("A8_2", 0.0)), format="%.8g")
                A10_2 = st.number_input("A10_2", value=safe_float(seed.get("A10_2", 0.0)), format="%.8g")

    with st.sidebar.expander("Light & Rays", expanded=True):
        light_source = st.selectbox("Light source", ["white"] + list(LIGHT_COLORS.keys()), index=(["white"] + list(LIGHT_COLORS.keys())).index(seed.get("light_color", "green")), format_func=lambda value: "White light (experimental)" if value == "white" else value)
        if light_source == "white":
            st.warning("White light is experimental: wavelengths use separate screen positions; the combined spot has not been validated.")
            wavelength_nm = st.slider("Reference wavelength", 380, 750, int(seed.get("wavelength_nm", 550)))
        else:
            wavelength_nm = st.slider("Wavelength", 300, 1500, int(seed.get("wavelength_nm", LIGHT_COLORS[light_source]["wavelength"])))
        incident_angle_deg = st.slider("Incident angle", -60, 60, int(seed.get("incident_angle_deg", 0)))
        beam_radius_mm = st.slider("Beam radius", 0.1, float(diameter_mm / 2), min(safe_float(seed.get("beam_radius_mm", 8.0)), float(diameter_mm / 2)), step=0.1)
        intensity = st.slider("Intensity", 0.0, 1.0, safe_float(seed.get("intensity", 1.0)), step=0.05)
        polarization = st.selectbox("Polarization", list(POLARIZATION_TYPES.keys()), index=list(POLARIZATION_TYPES.keys()).index(seed.get("polarization", "unpolarized")), format_func=lambda x: POLARIZATION_TYPES[x])
        high_accuracy_mode = st.checkbox("High Accuracy Mode", value=bool(seed.get("high_accuracy_mode", False)))
        ray_presets = {"Fast": 1000, "Medium": 10000, "High": 50000, "Ultra": 100000}
        preset_default = min(ray_presets, key=lambda name: abs(ray_presets[name] - int(seed.get("ray_count_calc", 10000))))
        ray_preset = st.selectbox("Ray preset", list(ray_presets.keys()), index=list(ray_presets.keys()).index(preset_default))
        ray_count_calc = st.slider("Calculation rays", 101, 100000, int(seed.get("ray_count_calc", ray_presets[ray_preset])), step=1)
        if st.button(f"Use {ray_preset} preset ({ray_presets[ray_preset]:,})", use_container_width=True):
            ray_count_calc = ray_presets[ray_preset]
            st.session_state.design_seed = {**dict(seed), "ray_count_calc": ray_count_calc}
            st.rerun()
        ray_count_display = st.slider("3D display rays", 11, 1000, int(seed.get("ray_count_display", 301)), step=1)
        default_sampling = "sobol" if high_accuracy_mode else seed.get("sampling_method", "polar_ring")
        sampling_method = st.selectbox("Sampling", ["sobol", "polar_ring", "uniform_grid", "random", "gaussian_beam"], index=["sobol", "polar_ring", "uniform_grid", "random", "gaussian_beam"].index(default_sampling if default_sampling in ["sobol", "polar_ring", "uniform_grid", "random", "gaussian_beam"] else "sobol"))
        density_dtype = st.selectbox("Numeric dtype", ["float64", "float32"], index=0 if seed.get("density_dtype", "float64") == "float64" else 1)
        packet_step_options = [4.0, 1.0, 0.25, 0.05]
        packet_step_mm = st.selectbox("Packet step (vacuum mm)", packet_step_options,
                                     index=packet_step_options.index(seed.get("packet_step_mm", 1.0)) if seed.get("packet_step_mm", 1.0) in packet_step_options else 1)
        if int(ray_count_calc) >= 100000:
            st.info("Ultra mode uses all 100,000 rays for spot analysis and up to 301 rays for 3D display.")

    with st.sidebar.expander("Coating", expanded=False):
        mode = st.radio("Mode", ["Beginner", "Advanced"], horizontal=True)
        coating_options = BEGINNER_COATINGS if mode == "Beginner" else list(COATINGS.keys())
        coating_seed = seed.get("coating", "uncoated")
        if coating_seed not in coating_options:
            coating_seed = coating_options[0]
        coating = st.selectbox("Lens coating", coating_options, index=coating_options.index(coating_seed), format_func=lambda x: COATINGS[x].get("display_name", COATINGS[x]["name"]))
        coating_parameters = coating_parameter_controls(coating)

    with st.sidebar.expander("Focus Screen", expanded=False):
        auto_place_screen_at_focus = st.checkbox("Auto place at calculated focus", value=bool(seed.get("auto_place_screen_at_focus", True)))
        screen_seed = safe_float(seed.get("screen_position_mm"), focal_length)
        screen_default = screen_seed if np.isfinite(screen_seed) and screen_seed > 0 else 100.0
        screen_position_mm = st.slider("Manual screen position", 1.0, 1200.0, min(1200.0, max(1.0, screen_default)), step=1.0, disabled=auto_place_screen_at_focus)
        screen_width_mm = st.slider("Screen width", 5.0, 200.0, safe_float(seed.get("screen_width_mm", 40.0)), step=1.0)
        screen_height_mm = st.slider("Screen height", 5.0, 200.0, safe_float(seed.get("screen_height_mm", 40.0)), step=1.0)
        auto_screen_size = st.checkbox("Auto screen size", value=bool(seed.get("auto_screen_size", True)))
        focus_method = st.selectbox("Focus method", ["minimum RMS focus", "paraxial focus", "lensmaker focus", "wavelength-specific best focus", "polychromatic best focus"], index=0)
        focus_best_criterion = st.selectbox("Best focus criterion", ["minimum RMS", "maximum density", "minimum EE80", "minimum geometric radius"], index=0)

    with st.sidebar.expander("Display", expanded=False):
        view_mode = st.selectbox("View", ["Perspective View", "Front View", "Side View", "Top View", "Isometric View"], index=4)
        show_grid = st.checkbox("Grid", value=False)
        show_axes = st.checkbox("Axes", value=True)
        show_optical_axis = st.checkbox("Optical axis", value=True)
        show_screen = st.checkbox("Focus screen", value=True)
        show_internal_rays = st.checkbox("Internal rays", value=True)
        show_reflected_rays = st.checkbox("Reflected rays", value=True)
        show_labels = st.checkbox("Labels", value=True)
        ray_opacity = st.slider("3D ray opacity", 0.05, 1.0, safe_float(seed.get("ray_opacity", 0.82)), step=0.05)
        ray_line_width = st.slider("3D ray line width", 1.0, 8.0, safe_float(seed.get("ray_line_width", 3.0)), step=0.25)
        spot_units = st.selectbox("Spot units", ["mm", "um"], index=0)
        show_spot_scatter = st.checkbox("Spot scatter", value=True)
        show_density_map = st.checkbox("Density heatmap", value=True)
        show_hexbin = st.checkbox("Hexbin density", value=False)
        show_marginal_histograms = st.checkbox("Histograms", value=True)
        spot_plot_type = st.selectbox("Spot plot type", ["Density Heatmap", "Scatter", "Hexbin", "Histogram"], index=["Density Heatmap", "Scatter", "Hexbin", "Histogram"].index(seed.get("spot_plot_type", "Density Heatmap")) if seed.get("spot_plot_type", "Density Heatmap") in ["Density Heatmap", "Scatter", "Hexbin", "Histogram"] else 0)
        density_colormap = st.selectbox("Density colormap", COLORMAPS, index=COLORMAPS.index(seed.get("density_colormap", "viridis")) if seed.get("density_colormap", "viridis") in COLORMAPS else 0)
        density_mode = st.checkbox("Density mode", value=True)
        smoothing_enabled = st.checkbox("Smoothing", value=True)
        density_smoothing = st.slider("Smoothing sigma", 0.0, 8.0, safe_float(seed.get("density_smoothing", 0.8)), step=0.1, disabled=not smoothing_enabled)
        density_opacity = st.slider("Density opacity", 0.1, 1.0, safe_float(seed.get("density_opacity", 0.95)), step=0.05)
        log_density = st.checkbox("Log scale", value=bool(seed.get("density_log_scale", False)))
        density_contour_lines = st.checkbox("Contour lines", value=bool(seed.get("density_contour_lines", False)))
        density_hexbin_size = st.slider("Hexbin size", 10, 200, int(seed.get("density_hexbin_size", 80)), step=5)
        spot_bins = st.slider("Bins", 50, 600, int(seed.get("density_histogram_bins", 300)), step=10)
        show_centroid = st.checkbox("Centroid", value=True)
        show_rms_circle = st.checkbox("RMS circle", value=True)
        show_EE80_circle = st.checkbox("EE80 circle", value=True)
        show_EE90_circle = st.checkbox("EE90 circle", value=True)
        show_Airy_disk = st.checkbox("Airy disk", value=True)

    design = {
        "lens_type": lens_type,
        "design_mode": design_mode,
        "catalog_lens": catalog_lens,
        "unlock_catalog_parameters": unlock_catalog_parameters,
        "diopter": diopter,
        "material": material,
        "medium": medium,
        "coating": coating,
        "wavelength_nm": wavelength_nm,
        "incident_angle_deg": incident_angle_deg,
        "ray_count": min(101, int(ray_count_display)),
        "ray_count_calc": int(ray_count_calc),
        "ray_count_display": int(ray_count_display),
        "sampling_method": sampling_method,
        "high_accuracy_mode": bool(high_accuracy_mode),
        "focus_method": focus_method,
        "focus_best_criterion": focus_best_criterion,
        "spot_units": spot_units,
        "beam_width_mm": beam_radius_mm * 2,
        "beam_radius_mm": beam_radius_mm,
        "intensity": intensity,
        "polarization": polarization,
        "diameter_mm": diameter_mm,
        "center_thickness_mm": center_thickness_mm,
        "edge_thickness_mm": edge_thickness_mm,
        "radius1_mm": radius1_mm,
        "radius2_mm": radius2_mm,
        "light_color": light_source,
        "auto_place_screen_at_focus": auto_place_screen_at_focus,
        "screen_position_mm": None if auto_place_screen_at_focus else screen_position_mm,
        "screen_width_mm": screen_width_mm,
        "screen_height_mm": screen_height_mm,
        "auto_screen_size": auto_screen_size,
        "coating_parameters": coating_parameters,
        "is_aspheric": bool(is_aspheric),
        "use_advanced_aspheric_ray_tracing": bool(use_advanced_aspheric_ray_tracing),
        "aspheric_strength": aspheric_strength,
        "conic_constant_k1": float(conic_constant_k1),
        "conic_constant_k2": float(conic_constant_k2),
        "A4_1": float(A4_1),
        "A6_1": float(A6_1),
        "A8_1": float(A8_1),
        "A10_1": float(A10_1),
        "A4_2": float(A4_2),
        "A6_2": float(A6_2),
        "A8_2": float(A8_2),
        "A10_2": float(A10_2),
        "density_colormap": density_colormap,
        "density_smoothing": float(density_smoothing),
        "density_opacity": float(density_opacity),
        "density_log_scale": bool(log_density),
        "density_contour_lines": bool(density_contour_lines),
        "density_hexbin_size": int(density_hexbin_size),
        "density_histogram_bins": int(spot_bins),
        "density_dtype": density_dtype,
        "packet_step_mm": packet_step_mm,
        "spot_plot_type": spot_plot_type,
        "ray_opacity": float(ray_opacity),
        "ray_line_width": float(ray_line_width),
    }
    lens_fields = ["lens_type", "diopter", "material", "medium", "coating", "wavelength_nm",
                   "diameter_mm", "center_thickness_mm", "edge_thickness_mm", "radius1_mm", "radius2_mm",
                   "is_aspheric", "conic_constant_k1", "conic_constant_k2",
                   "A4_1", "A6_1", "A8_1", "A10_1", "A4_2", "A6_2", "A8_2", "A10_2"]
    with st.sidebar.expander("Calculated lens", expanded=True):
        try:
            physical_lens = create_lens_from_diopter(**{key: design[key] for key in lens_fields})
            cardinal = physical_lens.cardinal_properties()
            st.write(f"**Calculated edge thickness (mm)** {physical_lens.properties.calculated_edge_thickness_mm:.6g}")
            st.write(f"**Effective focal length EFL (mm)** {cardinal['effective_focal_length_mm']:.6g}")
            st.write(f"**Back focal length BFL (mm)** {cardinal['back_focal_length_mm']:.6g}")
            st.caption("Kenar kalınlığı çap, yüzey yarıçapları ve merkez kalınlığından hesaplanır. Sıfır yarıçap değeri hedef optik güçten otomatik seçim yapar.")
        except ValueError as error:
            st.error(str(error))
    display = {
        "view_mode": view_mode,
        "show_grid": show_grid,
        "show_axes": show_axes,
        "show_optical_axis": show_optical_axis,
        "show_screen": show_screen,
        "show_internal_rays": show_internal_rays,
        "show_reflected_rays": show_reflected_rays,
        "show_labels": show_labels,
        "ray_opacity": ray_opacity,
        "ray_line_width": ray_line_width,
        "show_spot_scatter": show_spot_scatter,
        "show_density_map": show_density_map,
        "show_hexbin": show_hexbin,
        "show_marginal_histograms": show_marginal_histograms,
        "spot_bins": spot_bins,
        "density_colormap": density_colormap,
        "density_mode": density_mode,
        "density_smoothing": density_smoothing,
        "density_opacity": density_opacity,
        "log_density": log_density,
        "density_contour_lines": density_contour_lines,
        "density_hexbin_size": density_hexbin_size,
        "spot_plot_type": spot_plot_type,
        "show_centroid": show_centroid,
        "show_rms_circle": show_rms_circle,
        "show_EE80_circle": show_EE80_circle,
        "show_EE90_circle": show_EE90_circle,
        "show_Airy_disk": show_Airy_disk,
    }
    return design, display, mode


def build_3d_scene(results, design, display):
    fig = Visualization3D.create_lens_3d(
        results.get("3d_mesh", {}),
        focal_point=results.get("focal_point"),
        lens_name=f"{design['lens_type'].replace('_', ' ').title()} Lens",
        coating_key=design["coating"],
        show_optical_axis=display["show_optical_axis"],
        show_axes=display["show_axes"],
        show_grid=display["show_grid"],
        show_labels=display["show_labels"],
        view_mode=display["view_mode"],
    )
    Visualization3D.add_ray_paths_to_figure(
        fig,
        results.get("ray_paths", []),
        results.get("ray_markers", {}),
        show_internal_rays=display["show_internal_rays"],
        show_reflected_rays=display["show_reflected_rays"],
        show_labels=display["show_labels"],
        ray_opacity=display["ray_opacity"],
        ray_line_width=display["ray_line_width"],
    )
    Visualization3D.add_screen_to_figure(
        fig,
        results.get("screen", {}),
        results.get("spot_diagram", {}),
        show_screen=display["show_screen"],
        show_spot_diagram=True,
        show_grid=display["show_grid"],
    )
    fig.update_layout(height=720, margin=dict(l=0, r=0, t=36, b=0))
    return fig


def quality_level(value, low, high):
    if value is None:
        return "unknown"
    if value <= low:
        return "low"
    if value <= high:
        return "moderate"
    return "high"


def render_overview(results):
    spot = results.get("spot_diagram", {})
    screen = results.get("screen", {})
    summary = results.get("summary_table", {})
    perf = results.get("performance", {})
    cardinal_columns = st.columns(3)
    cardinal_columns[0].metric("Effective focal length (EFL)", f"{screen.get('effective_focal_length_mm', 0):.4f} mm")
    cardinal_columns[1].metric("Back focal length (BFL)", f"{screen.get('back_focal_length_mm', 0):.4f} mm")
    cardinal_columns[2].metric("Paraxial focus z", f"{screen.get('paraxial_focus_z_mm', 0):.4f} mm")
    cols = st.columns(4)
    cols[0].metric("RMS spot radius", f"{spot.get('spot_rms_radius_mm', 0):.5f} mm")
    cols[1].metric("Max spot radius", f"{spot.get('spot_max_radius_mm', 0):.5f} mm")
    cols[2].metric("Screen position", f"{screen.get('screen_position_mm', 0):.3f} mm")
    cols[3].metric("RMS / Airy", f"{spot.get('rms_to_airy_ratio', 0):.2f}")
    cols = st.columns(4)
    cols[0].metric("Centroid X/Y", f"{spot.get('spot_centroid_x_mm', 0):.4f}, {spot.get('spot_centroid_y_mm', 0):.4f}")
    cols[1].metric("Spot diameter", f"{spot.get('spot_rms_diameter_mm', 0):.5f} mm")
    cols[2].metric("Rays on screen", f"{spot.get('number_of_rays_hitting_screen', spot.get('number_of_rays_used', 0))}")
    cols[3].metric("Rays missed", f"{spot.get('number_of_rays_missing_screen', spot.get('number_of_rays_missed', 0))}")
    cols = st.columns(2)
    cols[0].metric("Computation time", f"{perf.get('computation_time_s', perf.get('ui_elapsed_s', 0)):.3f} s")
    cols[1].metric("Rays / second", f"{perf.get('rays_per_second', 0):,.0f}")
    design = st.session_state.get("lens_design", {})
    if design.get("is_aspheric") or str(design.get("lens_type", "")).startswith("aspheric_"):
        if st.button("Compare spherical vs aspheric", use_container_width=True):
            spherical_design = dict(design)
            spherical_design["is_aspheric"] = False
            spherical_design["use_advanced_aspheric_ray_tracing"] = False
            spherical_design["lens_type"] = {
                "aspheric_plano_convex": "plano_convex",
                "aspheric_biconvex": "biconvex",
                "aspheric_meniscus": "meniscus",
            }.get(spherical_design.get("lens_type"), spherical_design.get("lens_type"))
            spherical = OpticalSimulation(SimulationInput(**simulation_payload(spherical_design))).run_simulation()
            s_spot = spherical.get("spot_diagram", {})
            a_spot = results.get("spot_diagram", {})
            comparison = pd.DataFrame([
                {
                    "version": "spherical",
                    "rms_spot_radius_mm": s_spot.get("spot_rms_radius_mm"),
                    "max_spot_radius_mm": s_spot.get("spot_max_radius_mm"),
                    "best_focus_position_mm": spherical.get("screen", {}).get("screen_position_mm"),
                    "spherical_aberration_estimate": s_spot.get("spherical_aberration_estimate"),
                },
                {
                    "version": "aspheric",
                    "rms_spot_radius_mm": a_spot.get("spot_rms_radius_mm"),
                    "max_spot_radius_mm": a_spot.get("spot_max_radius_mm"),
                    "best_focus_position_mm": results.get("screen", {}).get("screen_position_mm"),
                    "spherical_aberration_estimate": a_spot.get("spherical_aberration_estimate"),
                },
            ])
            st.session_state.aspheric_comparison = comparison
        if "aspheric_comparison" in st.session_state:
            st.dataframe(st.session_state.aspheric_comparison, use_container_width=True)
    st.dataframe(pd.DataFrame(summary.items(), columns=["Metric", "Value"]), use_container_width=True)


def render_spot_map(results, design, display, key_prefix="spot_map"):
    spot = results.get("spot_diagram", {})
    if not spot.get("spots"):
        st.warning("No valid spot hits found on the screen. Check focus plane, ray directions, or screen size.")
        return
    stats = compute_spot_statistics(
        spot,
        bins=display["spot_bins"],
        units=design["spot_units"],
        smoothing=display["density_smoothing"],
    )
    cols = st.columns(4)
    cols[0].metric("Peak density", f"{stats.get('peak_density', 0):.4g}")
    cols[1].metric("Peak location", f"{stats.get('peak_density_location', (0, 0))[0]:.4g}, {stats.get('peak_density_location', (0, 0))[1]:.4g}")
    cols[2].metric("Compactness", f"{stats.get('spot_compactness', 0):.3f}")
    cols[3].metric("Weighted RMS", f"{stats.get('intensity_weighted_rms', 0):.5g} {design['spot_units']}")
    title = (
        f"Spot Diagram | {design['wavelength_nm']} nm | {design['lens_type']} | "
        f"aperture {design['diameter_mm']:.1f} mm | f/{spot.get('f_number', 0):.2f} | "
        f"{design['coating']} | rays {design['ray_count_calc']} | {results.get('screen', {}).get('focus_method_used', '')}"
    )
    plot_type = display.get("spot_plot_type", "Density Heatmap")
    sub_tabs = st.tabs(["Density Heatmap", "Scatter", "Hexbin", "Histogram", "RGB Composite"])
    with sub_tabs[0]:
        if display["show_density_map"] and plot_type == "Density Heatmap":
            density = compute_density_map(
                spot,
                bins=display["spot_bins"],
                units=design["spot_units"],
                smoothing=display["density_smoothing"],
                log_scale=display["log_density"],
            )
            if density.get("valid_ray_count", 0) == 0:
                st.warning("No valid spot hits available for density map.")
            st.plotly_chart(
                plot_density_heatmap(
                    spot,
                    bins=display["spot_bins"],
                    colormap=display["density_colormap"],
                    smoothing=display["density_smoothing"],
                    opacity=display["density_opacity"],
                    log_scale=display["log_density"],
                    contour_lines=display["density_contour_lines"],
                    units=design["spot_units"],
                ),
                use_container_width=True,
                key=f"{key_prefix}_density_heatmap",
                config=PLOTLY_CONFIG,
            )
        else:
            st.info("Select Density Heatmap in the sidebar to show the color map.")
    with sub_tabs[1]:
        if display["show_spot_scatter"] and plot_type == "Scatter":
            st.pyplot(
                plot_spot_diagram(
                    spot,
                    units=design["spot_units"],
                    density_mode=False,
                    show_rms_circle=display["show_rms_circle"],
                    show_EE80_circle=display["show_EE80_circle"],
                    show_EE90_circle=display["show_EE90_circle"],
                    show_Airy_disk=display["show_Airy_disk"],
                    airy_radius_mm=spot.get("airy_radius_mm"),
                    title=title,
                )
            )
        else:
            st.info("Select Scatter in the sidebar to show sample points.")
    with sub_tabs[2]:
        if display["show_hexbin"] and plot_type == "Hexbin":
            st.pyplot(
                plot_hexbin_map(
                    spot,
                    bins=display["density_hexbin_size"],
                    colormap=display["density_colormap"],
                    log_scale=display["log_density"],
                    units=design["spot_units"],
                )
            )
        else:
            st.info("Select Hexbin in the sidebar to show hexbin density.")
    with sub_tabs[3]:
        if display["show_marginal_histograms"] and plot_type == "Histogram":
            st.pyplot(plot_spot_2d_histogram(spot, bins=display["spot_bins"], log_density=display["log_density"], units=design["spot_units"]))
        else:
            st.info("Select Histogram in the sidebar to show histograms.")
    with sub_tabs[4]:
        st.plotly_chart(
            plot_rgb_density(
                spot,
                bins=display["spot_bins"],
                smoothing=display["density_smoothing"],
                units=design["spot_units"],
            ),
            use_container_width=True,
            key=f"{key_prefix}_rgb_density",
            config=PLOTLY_CONFIG,
        )


def render_focus_scan(results):
    screen = results.get("screen", {})
    spot = results.get("spot_diagram", {})
    scan = screen.get("focus_scan_curve", {})
    if not scan.get("screen_position_mm") or not scan.get("rms_radius_mm"):
        st.warning("Focus scan data is not available.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=scan["screen_position_mm"], y=scan["rms_radius_mm"], mode="lines", name="RMS spot radius"))
    if scan.get("peak_density"):
        fig.add_trace(go.Scatter(x=scan["screen_position_mm"], y=scan["peak_density"], mode="lines", name="Peak density", yaxis="y2", opacity=0.55))
    if scan.get("spot_compactness"):
        fig.add_trace(go.Scatter(x=scan["screen_position_mm"], y=scan["spot_compactness"], mode="lines", name="Compactness", yaxis="y3", opacity=0.55))
    best_x = screen.get("best_focus_x_mm", screen.get("screen_position_mm"))
    best_rms = screen.get("best_focus_rms_radius_mm", spot.get("spot_rms_radius_mm"))
    fig.add_trace(go.Scatter(x=[best_x], y=[best_rms], mode="markers+text", marker=dict(size=10, color="#ef476f"), text=["Minimum RMS"], name="Minimum RMS"))
    current = screen.get("screen_position_mm")
    if current is not None:
        fig.add_vline(x=current, line_dash="dot", line_color="#5bc0eb", annotation_text="Current screen")
    paraxial = screen.get("focal_length_from_diopter_mm")
    if paraxial is not None:
        fig.add_vline(x=paraxial, line_dash="dash", line_color="#56d364", annotation_text="Paraxial focus")
    fig.update_layout(
        xaxis_title="Screen position (mm)",
        yaxis_title="RMS spot radius (mm)",
        yaxis2=dict(title="Peak density", overlaying="y", side="right", showgrid=False),
        yaxis3=dict(title="Compactness", overlaying="y", side="right", position=0.94, showgrid=False, range=[0, 1]),
        height=470,
    )
    st.plotly_chart(fig, use_container_width=True, key="focus_scan_tab", config=PLOTLY_CONFIG)
    if paraxial is not None and best_x is not None:
        st.info(f"Paraxial focus - best focus = {paraxial - best_x:.4f} mm")


def render_ray_fan(results):
    fan = results.get("spot_diagram", {}).get("ray_fan", {})
    if not fan.get("pupil_x_mm"):
        st.warning("Ray fan data is not available.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=fan["pupil_x_mm"], y=fan["screen_x_mm"], mode="markers", marker=dict(size=4, color=fan.get("wavelength_nm", []), colorscale="Turbo", showscale=True), name="Pupil X vs Screen X"))
    fig.add_trace(go.Scattergl(x=fan["pupil_y_mm"], y=fan["screen_y_mm"], mode="markers", marker=dict(size=4, color=fan.get("wavelength_nm", []), colorscale="Turbo", showscale=False), name="Pupil Y vs Screen Y"))
    fig.update_layout(xaxis_title="Pupil coordinate (mm)", yaxis_title="Screen coordinate (mm)", height=520)
    st.plotly_chart(fig, use_container_width=True, key="ray_fan_tab", config=PLOTLY_CONFIG)


def render_aberrations(results):
    spot = results.get("spot_diagram", {})
    rows = [
        ("Spot halo width (mm)", spot.get("spot_halo_width_mm"), quality_level(spot.get("spot_halo_width_mm"), 0.02, 0.15)),
        ("Spot centroid offset (mm)", spot.get("spot_centroid_offset_mm"), quality_level(spot.get("spot_centroid_offset_mm"), 0.02, 0.15)),
        ("Spot elongation (mm)", spot.get("spot_elongation_mm"), quality_level(spot.get("spot_elongation_mm"), 0.02, 0.15)),
        ("Spot radius variance (mm²)", spot.get("spot_radius_variance_mm2"), quality_level(spot.get("spot_radius_variance_mm2"), 0.001, 0.03)),
        ("Spot decenter ratio", spot.get("spot_decenter_ratio"), quality_level(spot.get("spot_decenter_ratio"), 0.05, 0.25)),
        ("Chromatic focal shift (mm)", spot.get("chromatic_focal_shift"), quality_level(spot.get("chromatic_focal_shift"), 0.05, 0.5)),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Metric", "Estimate", "Interpretation"]), use_container_width=True)


def render_chromatic(results):
    multi = results.get("multi_wavelength_spot", {})
    if not multi:
        st.info("Set Light Source to white to compute red / green / blue chromatic focus metrics.")
        return
    df = pd.DataFrame(multi).T
    st.dataframe(df, use_container_width=True)
    focus_vals = [v.get("focus_x_mm") for v in multi.values() if v.get("focus_x_mm") is not None]
    rms_vals = [v.get("rms_radius_mm") for v in multi.values() if v.get("rms_radius_mm") is not None]
    cols = st.columns(2)
    cols[0].metric("Longitudinal chromatic aberration", f"{max(focus_vals) - min(focus_vals):.4f} mm" if len(focus_vals) >= 2 else "-")
    cols[1].metric("Transverse chromatic spread", f"{max(rms_vals) - min(rms_vals):.5f} mm" if len(rms_vals) >= 2 else "-")
    render_spot_map(results, st.session_state.lens_design, st.session_state.display_options, key_prefix="chromatic_spot_map")


def export_bundle(results, design, scene_fig):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    runs_root = PROJECT_ROOT / "results"
    staging_dir = runs_root / (".pending_" + run_id)
    final_dir = runs_root / run_id
    data_dir = staging_dir / "results"
    figure_dir = staging_dir / "output_figures"
    try:
        data_dir.mkdir(parents=True, exist_ok=False)
        figure_dir.mkdir()
        csv_path = data_dir / "simulation_results.csv"
        json_path = data_dir / "spot_metrics.json"
        stats_path = data_dir / "spot_statistics.json"
        html_path = figure_dir / "3d_scene.html"
        density_html_path = figure_dir / "density_heatmap.html"
        sample_csv_path = data_dir / "spot_points_sample.csv"
        pd.DataFrame(results.get("summary_table", {}).items(), columns=["Metric", "Value"]).to_csv(csv_path, index=False)
        with json_path.open("w", encoding="utf-8") as f:
            json.dump({**results.get("spot_diagram", {}), "app_version": __version__}, f, indent=2, default=str)
        spot = results.get("spot_diagram", {})
        stats = compute_spot_statistics(
            spot, bins=int(design.get("density_histogram_bins", 120)),
            units=design["spot_units"], smoothing=float(design.get("density_smoothing", 0.0)),
        )
        with stats_path.open("w", encoding="utf-8") as f:
            json.dump({**stats, "app_version": __version__}, f, indent=2, default=str)
        render_density_png(spot, design, figure_dir / "density_heatmap.png")
        plot_density_heatmap(
            spot, bins=int(design.get("density_histogram_bins", 300)),
            colormap=design.get("density_colormap", "viridis"),
            smoothing=float(design.get("density_smoothing", 0.0)),
            log_scale=bool(design.get("density_log_scale", False)),
            units=design["spot_units"],
        ).write_html(density_html_path)
        pd.DataFrame(spot.get("spots", [])[:20000]).to_csv(sample_csv_path, index=False)
        if design.get("design_mode") == "Catalog Lens" and design.get("catalog_lens") in LENS_CATALOG:
            with (data_dir / "selected_catalog_lens.json").open("w", encoding="utf-8") as f:
                json.dump(LENS_CATALOG[design["catalog_lens"]], f, indent=2, default=str)
        aspheric_params = {key: design.get(key) for key in [
            "is_aspheric", "aspheric_strength", "use_advanced_aspheric_ray_tracing",
            "conic_constant_k1", "conic_constant_k2", "A4_1", "A6_1", "A8_1", "A10_1",
            "A4_2", "A6_2", "A8_2", "A10_2"
        ]}
        with (data_dir / "aspheric_parameters.json").open("w", encoding="utf-8") as f:
            json.dump(aspheric_params, f, indent=2, default=str)
        if design.get("is_aspheric"):
            render_aspheric_profile_png(design, figure_dir / "aspheric_profile.png")
        if "aspheric_comparison" in st.session_state:
            st.session_state.aspheric_comparison.to_csv(data_dir / "spherical_vs_aspheric_metrics.csv", index=False)
            render_aspheric_comparison_png(st.session_state.aspheric_comparison, figure_dir / "spherical_vs_aspheric_spot.png")
            render_aspheric_comparison_png(st.session_state.aspheric_comparison, figure_dir / "spherical_vs_aspheric_focus_scan.png", metric="best_focus_position_mm")
        plot_hexbin_map(
            spot, bins=int(design.get("density_hexbin_size", 80)),
            colormap=design.get("density_colormap", "magma"),
            log_scale=bool(design.get("density_log_scale", False)),
            units=design["spot_units"],
        ).savefig(figure_dir / "hexbin_map.png", dpi=180)
        render_rgb_density_png(spot, design, figure_dir / "rgb_spot_map.png")
        plot_spot_2d_histogram(spot, bins=int(design.get("density_histogram_bins", 120))).savefig(figure_dir / "spot_histograms.png", dpi=180)
        render_focus_png(results, figure_dir / "focus_scan.png")
        render_ray_fan_png(results, figure_dir / "ray_fan.png")
        scene_fig.write_html(html_path)
        os.replace(staging_dir, final_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return tuple(str(final_dir / path.relative_to(staging_dir)) for path in
                 (csv_path, json_path, stats_path, html_path, density_html_path, sample_csv_path))

def render_density_png(spot, design, path):
    import matplotlib.pyplot as plt
    cmap = design.get("density_colormap", "viridis")
    if cmap == "grayscale":
        cmap = "gray"
    if cmap == "spectral":
        cmap = "Spectral"
    density = compute_density_map(
        spot,
        bins=int(design.get("density_histogram_bins", 120)),
        units=design["spot_units"],
        smoothing=float(design.get("density_smoothing", 0.0)),
        log_scale=bool(design.get("density_log_scale", False)),
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(
        density["display_density"].T,
        origin="lower",
        extent=[density["x_edges"][0], density["x_edges"][-1], density["y_edges"][0], density["y_edges"][-1]],
        cmap=cmap,
        aspect="equal",
    )
    fig.colorbar(image, ax=ax, label="rays/mm²")
    ax.set_xlabel(f"Screen X ({density['units']})")
    ax.set_ylabel(f"Screen Y ({density['units']})")
    ax.set_title("Density Heatmap")
    fig.tight_layout()
    fig.savefig(path, dpi=180)


def render_rgb_density_png(spot, design, path):
    import matplotlib.pyplot as plt
    rgb = compute_rgb_density_map(
        spot,
        bins=int(design.get("density_histogram_bins", 120)),
        units=design["spot_units"],
        smoothing=float(design.get("density_smoothing", 0.0)),
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(rgb["rgb"].transpose(1, 0, 2), origin="lower", aspect="equal")
    ax.set_title("RGB Composite Spot Density")
    ax.set_xlabel(f"Screen X ({rgb['units']})")
    ax.set_ylabel(f"Screen Y ({rgb['units']})")
    fig.tight_layout()
    fig.savefig(path, dpi=180)


def render_aspheric_profile_png(design, path):
    import matplotlib.pyplot as plt
    r = np.linspace(0, float(design.get("diameter_mm", 25.0)) / 2.0, 240)
    z_asphere = aspheric_sag(
        r,
        max(float(design.get("radius1_mm", 40.0)), 1e-6),
        float(design.get("conic_constant_k1", 0.0)),
        float(design.get("A4_1", 0.0)),
        float(design.get("A6_1", 0.0)),
        float(design.get("A8_1", 0.0)),
        float(design.get("A10_1", 0.0)),
    )
    z_sphere = aspheric_sag(r, max(float(design.get("radius1_mm", 40.0)), 1e-6), 0.0, 0.0, 0.0, 0.0, 0.0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(r, z_sphere, label="Spherical")
    ax.plot(r, z_asphere, label="Aspheric")
    ax.set_xlabel("Radius r (mm)")
    ax.set_ylabel("Sag z (mm)")
    ax.set_title("Aspheric Profile")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)


def render_aspheric_comparison_png(df, path, metric="rms_spot_radius_mm"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["version"], df[metric])
    ax.set_ylabel(metric)
    ax.set_title("Spherical vs Aspheric")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)


def render_focus_png(results, path):
    import matplotlib.pyplot as plt
    scan = results.get("screen", {}).get("focus_scan_curve", {})
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(scan.get("screen_position_mm", []), scan.get("rms_radius_mm", []))
    ax.set_xlabel("Screen position (mm)")
    ax.set_ylabel("RMS spot radius (mm)")
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=180)


def render_ray_fan_png(results, path):
    import matplotlib.pyplot as plt
    fan = results.get("spot_diagram", {}).get("ray_fan", {})
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(fan.get("pupil_x_mm", []), fan.get("screen_x_mm", []), s=4, label="X fan")
    ax.scatter(fan.get("pupil_y_mm", []), fan.get("screen_y_mm", []), s=4, label="Y fan")
    ax.set_xlabel("Pupil coordinate (mm)")
    ax.set_ylabel("Screen coordinate (mm)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=180)


inject_styles()
if "simulation_results" not in st.session_state:
    st.session_state.simulation_results = None
if "lens_design" not in st.session_state:
    st.session_state.lens_design = DEFAULT_DESIGN.copy()

design, display, sidebar_mode = sidebar()
st.session_state.display_options = display

simulate = st.sidebar.button("Run simulation", type="primary", use_container_width=True)
auto_update = st.session_state.simulation_results is not None and st.session_state.lens_design != design
if simulate or auto_update:
    try:
        updated_results = run_simulation(design)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.session_state.lens_design = design
    st.session_state.simulation_results = updated_results

results = st.session_state.simulation_results
header(design, results)

analysis_tab, photon_tab = st.tabs(["Optik analiz", "Foton paketi"])
with photon_tab:
    st.caption("Seçili tasarımın zaman adımlı paket görünümü. Başlat ile ilerlet, zaman adımı seçimiyle izi sıklaştır.")
    photon_results = results
    if photon_results is None:
        preview_design = {**design, "ray_count": 101, "ray_count_calc": 101}
        try:
            photon_results = run_cached_simulation(json.dumps(preview_design, sort_keys=True), ENGINE_VERSION)
        except ValueError as error:
            st.error(str(error))
    photon_data = photon_results.get("packet_animation") if photon_results else None
    if photon_data:
        import streamlit.components.v1 as components
        components.html(render_document(photon_data), height=1150, scrolling=True)
    else:
        st.info("Bu tasarımda ekrana doğru çıkan bir paket bulunamadı. Lens, ışın açısı ve ekran konumunu kontrol et.")

with analysis_tab:
    if results is None:
        st.markdown("<div class='ols-note'>Use the sidebar controls, then run the simulation to view the 3D scene and analysis dashboard. Foton paketi sekmesinden zaman adımlı deneyi açabilirsin.</div>", unsafe_allow_html=True)
    else:
        for warning in results.get("geometry_warnings", []):
            st.warning(warning)
        for warning in results.get("spot_diagram", {}).get("warnings", []):
            st.warning(warning)

        scene_fig = build_3d_scene(results, design, display)
        st.plotly_chart(scene_fig, use_container_width=True, key="main_3d_scene", config=PLOTLY_CONFIG)

        tabs = st.tabs(["Overview", "Spot Map", "Focus Scan", "Ray Fan", "Spot statistics", "Chromatic", "Export"])
        with tabs[0]:
            render_overview(results)
        with tabs[1]:
            render_spot_map(results, design, display, key_prefix="spot_map")
        with tabs[2]:
            render_focus_scan(results)
        with tabs[3]:
            render_ray_fan(results)
        with tabs[4]:
            render_aberrations(results)
        with tabs[5]:
            render_chromatic(results)
        with tabs[6]:
            st.download_button(
                "Save current design",
                data=json.dumps({**design, "schema_version": DESIGN_SCHEMA_VERSION, "app_version": __version__, "units": DESIGN_UNITS}, indent=2),
                file_name="optical_lens_design.json",
                mime="application/json",
                use_container_width=True,
            )
            if st.button("Export full analysis bundle", use_container_width=True):
                csv_path, json_path, stats_path, html_path, density_html_path, sample_csv_path = export_bundle(results, design, scene_fig)
                st.success(f"Saved analysis bundle: {Path(csv_path).parents[1].name}")
