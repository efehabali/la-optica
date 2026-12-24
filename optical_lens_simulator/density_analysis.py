"""
Density and color-map analysis for high ray-count spot diagrams.

Spot maps are shown in the screen plane. The app labels the optical axis as X,
so spot-diagram coordinates are the transverse Y-Z plane.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


COLORMAPS = [
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "turbo",
    "jet",
    "hot",
    "grayscale",
]


def _plotly_colormap(name: str) -> str:
    mapping = {"grayscale": "Greys", "gray": "Greys"}
    return mapping.get((name or "viridis").lower(), name or "Viridis")


def _matplotlib_colormap(name: str) -> str:
    mapping = {"grayscale": "gray"}
    return mapping.get((name or "viridis").lower(), name or "viridis")


def extract_spot_arrays(metrics: Dict, units: str = "mm",
                        dtype=np.float64) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Return valid spot_y, spot_z, radius, intensity arrays."""
    spots = metrics.get("spots", []) if metrics else []
    scale = 1000.0 if units in ("um", "µm", "Âµm", "Ã‚Âµm") else 1.0
    label = "um" if scale != 1.0 else "mm"
    spot_y = np.asarray([s.get("spot_y_mm", s.get("x_mm", np.nan)) for s in spots], dtype=dtype) * scale
    spot_z = np.asarray([s.get("spot_z_mm", s.get("y_mm", np.nan)) for s in spots], dtype=dtype) * scale
    intensity = np.asarray([s.get("intensity", 1.0) for s in spots], dtype=dtype)
    mask = np.isfinite(spot_y) & np.isfinite(spot_z) & np.isfinite(intensity) & (intensity > 0)
    spot_y = spot_y[mask]
    spot_z = spot_z[mask]
    intensity = intensity[mask]
    if len(spot_y):
        weight_sum = float(np.sum(intensity))
        cy = float(np.sum(spot_y * intensity) / weight_sum) if weight_sum > 0 else float(np.mean(spot_y))
        cz = float(np.sum(spot_z * intensity) / weight_sum) if weight_sum > 0 else float(np.mean(spot_z))
        radius = np.sqrt((spot_y - cy) ** 2 + (spot_z - cz) ** 2).astype(dtype, copy=False)
    else:
        radius = np.asarray([], dtype=dtype)
    return spot_y, spot_z, radius, intensity, label


def apply_gaussian_smoothing(density: np.ndarray, sigma: float = 0.0) -> np.ndarray:
    sigma = float(sigma or 0.0)
    if sigma <= 0:
        return density
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(density, sigma=sigma)
    except Exception:
        return density


def _density_from_arrays(spot_y, spot_z, intensity=None, bins: int = 300,
                         range=None, log_scale: bool = False,
                         smoothing: float = 0.0, units: str = "mm",
                         dtype=np.float64) -> Dict:
    spot_y = np.asarray(spot_y, dtype=dtype)
    spot_z = np.asarray(spot_z, dtype=dtype)
    if intensity is None:
        intensity = np.ones_like(spot_y, dtype=dtype)
    else:
        intensity = np.asarray(intensity, dtype=dtype)
    n = min(len(spot_y), len(spot_z), len(intensity))
    spot_y = spot_y[:n]
    spot_z = spot_z[:n]
    intensity = intensity[:n]
    mask = np.isfinite(spot_y) & np.isfinite(spot_z) & np.isfinite(intensity) & (intensity > 0)
    spot_y = spot_y[mask]
    spot_z = spot_z[mask]
    intensity = intensity[mask]
    bins = int(np.clip(bins, 8, 600))
    label = "um" if units in ("um", "µm", "Âµm", "Ã‚Âµm") else "mm"

    if len(spot_y) == 0:
        empty = np.zeros((bins, bins), dtype=dtype)
        edges = np.linspace(-1, 1, bins + 1, dtype=dtype)
        centers = np.linspace(-1, 1, bins, dtype=dtype)
        return {
            "density_grid": empty,
            "density": empty,
            "display_density": empty,
            "y_edges": edges,
            "z_edges": edges,
            "x_edges": edges,
            "y_plot_edges": edges,
            "y_centers": centers,
            "z_centers": centers,
            "x_centers": centers,
            "peak_density": 0.0,
            "max_density": 0.0,
            "peak_location_yz": (0.0, 0.0),
            "peak_location": (0.0, 0.0),
            "valid_ray_count": 0,
            "units": label,
            "warnings": ["No valid spot hits available for density map."],
        }

    if range is None:
        pad_y = max(float(np.ptp(spot_y)) * 0.06, 1e-6)
        pad_z = max(float(np.ptp(spot_z)) * 0.06, 1e-6)
        range = [
            (float(np.min(spot_y) - pad_y), float(np.max(spot_y) + pad_y)),
            (float(np.min(spot_z) - pad_z), float(np.max(spot_z) + pad_z)),
        ]

    hist, y_edges, z_edges = np.histogram2d(
        spot_y,
        spot_z,
        bins=bins,
        range=range,
        weights=intensity,
    )
    # Intensity per unit area (mm^2 or um^2): divide each bin's summed intensity by
    # the bin area, so values do not depend on the number of bins.
    bin_area = float(np.diff(y_edges)[0] * np.diff(z_edges)[0])
    if not bin_area > 0.0:
        bin_area = 1.0
    count_grid = hist.astype(dtype, copy=False)
    density = apply_gaussian_smoothing(count_grid / bin_area, sigma=smoothing).astype(dtype, copy=False)
    display_density = np.log10(density + 1.0) if log_scale else density
    y_centers = ((y_edges[:-1] + y_edges[1:]) / 2.0).astype(dtype, copy=False)
    z_centers = ((z_edges[:-1] + z_edges[1:]) / 2.0).astype(dtype, copy=False)
    peak = float(np.nanmax(density)) if density.size else 0.0
    peak_idx = np.unravel_index(int(np.nanargmax(density)), density.shape) if peak > 0 else (0, 0)
    peak_location = (float(y_centers[peak_idx[0]]), float(z_centers[peak_idx[1]]))
    return {
        "density_grid": density,
        "density": density,
        "count_grid": count_grid,
        "bin_area": bin_area,
        "display_density": display_density,
        "y_edges": y_edges.astype(dtype, copy=False),
        "z_edges": z_edges.astype(dtype, copy=False),
        "x_edges": y_edges.astype(dtype, copy=False),
        "y_plot_edges": z_edges.astype(dtype, copy=False),
        "y_centers": y_centers,
        "z_centers": z_centers,
        "x_centers": y_centers,
        "peak_density": peak,
        "max_density": peak,
        "peak_location_yz": peak_location,
        "peak_location": peak_location,
        "valid_ray_count": int(len(spot_y)),
        "units": label,
        "warnings": [],
    }


def compute_density_map(metrics_or_y, spot_z=None, intensity=None, bins: int = 300,
                        range=None, log_scale: bool = False, smoothing: float = 0.0,
                        units: str = "mm", dtype=np.float64) -> Dict:
    """
    Compute a Y-Z density map.

    Accepted forms:
    - compute_density_map(metrics_dict, bins=300)
    - compute_density_map(spot_y, spot_z, intensity=None, bins=300)
    """
    if isinstance(metrics_or_y, dict) and spot_z is None:
        y, z, _radius, weights, label = extract_spot_arrays(metrics_or_y, units=units, dtype=dtype)
        return _density_from_arrays(y, z, weights, bins=bins, range=range,
                                    log_scale=log_scale, smoothing=smoothing,
                                    units=label, dtype=dtype)
    return _density_from_arrays(metrics_or_y, spot_z, intensity, bins=bins, range=range,
                                log_scale=log_scale, smoothing=smoothing,
                                units=units, dtype=dtype)


def compute_hexbin_density(metrics: Dict, bins: int = 80, units: str = "mm",
                           dtype=np.float64) -> Dict:
    y, z, radius, intensity, label = extract_spot_arrays(metrics, units=units, dtype=dtype)
    return {"x": y, "y": z, "radius": radius, "intensity": intensity, "bins": int(bins), "units": label}


def compute_kde_density(metrics: Dict, bins: int = 300, units: str = "mm",
                        smoothing: float = 0.0, dtype=np.float64) -> Dict:
    y, z, _radius, intensity, label = extract_spot_arrays(metrics, units=units, dtype=dtype)
    if len(y) < 5:
        return compute_density_map(metrics, bins=bins, units=units, smoothing=smoothing, dtype=dtype)
    try:
        from scipy.stats import gaussian_kde
        pad_y = max(float(np.ptp(y)) * 0.06, 1e-6)
        pad_z = max(float(np.ptp(z)) * 0.06, 1e-6)
        yi = np.linspace(float(np.min(y) - pad_y), float(np.max(y) + pad_y), int(bins))
        zi = np.linspace(float(np.min(z) - pad_z), float(np.max(z) + pad_z), int(bins))
        yy, zz = np.meshgrid(yi, zi, indexing="ij")
        kde = gaussian_kde(np.vstack([y, z]), weights=intensity)
        density = kde(np.vstack([yy.ravel(), zz.ravel()])).reshape(yy.shape).astype(dtype)
        density = apply_gaussian_smoothing(density, sigma=smoothing).astype(dtype, copy=False)
        peak_idx = np.unravel_index(int(np.nanargmax(density)), density.shape)
        return {
            "density_grid": density,
            "density": density,
            "display_density": density,
            "y_centers": yi.astype(dtype, copy=False),
            "z_centers": zi.astype(dtype, copy=False),
            "x_centers": yi.astype(dtype, copy=False),
            "peak_density": float(np.nanmax(density)),
            "max_density": float(np.nanmax(density)),
            "peak_location_yz": (float(yi[peak_idx[0]]), float(zi[peak_idx[1]])),
            "peak_location": (float(yi[peak_idx[0]]), float(zi[peak_idx[1]])),
            "valid_ray_count": int(len(y)),
            "units": label,
            "warnings": [],
        }
    except Exception:
        return compute_density_map(metrics, bins=bins, units=units, smoothing=max(smoothing, 1.0), dtype=dtype)


def compute_rgb_density_map(metrics: Dict, bins: int = 300, units: str = "mm",
                            smoothing: float = 0.0, dtype=np.float64) -> Dict:
    spots = metrics.get("spots", []) if metrics else []
    channels = []
    for low, high in [(590, 760), (500, 589), (380, 499)]:
        filtered = {
            "spots": [
                s for s in spots
                if low <= float(s.get("wavelength", s.get("wavelength_nm", 550))) <= high
            ]
        }
        density = compute_density_map(filtered, bins=bins, units=units, smoothing=smoothing, dtype=dtype)
        channel = density["density"]
        peak = float(np.nanmax(channel)) if channel.size else 0.0
        channels.append(channel / peak if peak > 0 else channel)
    if all(ch.size == 0 or np.nanmax(ch) <= 0 for ch in channels):
        density = compute_density_map(metrics, bins=bins, units=units, smoothing=smoothing, dtype=dtype)
        base = density["density"]
        peak = float(np.nanmax(base)) if base.size else 0.0
        norm = base / peak if peak > 0 else base
        channels = [norm, norm, norm]
    else:
        density = compute_density_map(metrics, bins=bins, units=units, smoothing=smoothing, dtype=dtype)
    rgb = np.dstack(channels).clip(0, 1)
    return {"rgb": rgb, "y_centers": density["y_centers"], "z_centers": density["z_centers"], "units": density["units"]}


def compute_spot_statistics(metrics: Dict, bins: int = 300, units: str = "mm",
                            smoothing: float = 0.0, dtype=np.float64) -> Dict:
    y, z, radius, intensity, label = extract_spot_arrays(metrics, units=units, dtype=dtype)
    density = compute_density_map(metrics, bins=bins, units=units, smoothing=smoothing, dtype=dtype)
    if len(y) == 0:
        return {
            "peak_intensity_location": (0.0, 0.0),
            "peak_density": 0.0,
            "peak_density_location": (0.0, 0.0),
            "spot_uniformity": 0.0,
            "spot_compactness": 0.0,
            "spot_skewness": 0.0,
            "spot_kurtosis": 0.0,
            "intensity_weighted_rms": 0.0,
            "density_units": "Rays per bin",
        }
    max_i_idx = int(np.argmax(intensity))
    total_i = float(np.sum(intensity))
    weighted_rms = float(np.sqrt(np.sum((radius ** 2) * intensity) / max(total_i, 1e-12)))
    r_std = float(np.std(radius))
    centered = radius - float(np.mean(radius))
    skewness = float(np.mean(centered ** 3) / max(r_std ** 3, 1e-12))
    kurtosis = float(np.mean(centered ** 4) / max(r_std ** 4, 1e-12) - 3.0)
    positive_density = density["density"][density["density"] > 0]
    uniformity = 0.0
    if len(positive_density):
        uniformity = float(np.clip(1.0 - np.std(positive_density) / max(np.mean(positive_density), 1e-12), 0.0, 1.0))
    max_radius = float(np.max(radius)) if len(radius) else 0.0
    compactness = float(1.0 - min(weighted_rms / max(max_radius, 1e-12), 1.0)) if max_radius > 0 else 1.0
    return {
        "peak_intensity_location": (float(y[max_i_idx]), float(z[max_i_idx])),
        "peak_density": float(density["peak_density"]),
        "peak_density_location": density["peak_location_yz"],
        "spot_uniformity": uniformity,
        "spot_compactness": compactness,
        "spot_skewness": skewness,
        "spot_kurtosis": kurtosis,
        "intensity_weighted_rms": weighted_rms,
        "density_units": "Rays per bin",
    }


def plot_density_heatmap(metrics: Dict, bins: int = 300, colormap: str = "viridis",
                         smoothing: float = 0.0, opacity: float = 1.0,
                         log_scale: bool = False, contour_lines: bool = False,
                         units: str = "mm"):
    import plotly.graph_objects as go
    density = compute_density_map(metrics, bins=bins, units=units, smoothing=smoothing, log_scale=log_scale)
    fig = go.Figure()
    if density["valid_ray_count"] == 0:
        fig.update_layout(title="No valid spot hits available for density map.", height=540)
        return fig
    trace_cls = go.Contour if contour_lines else go.Heatmap
    kwargs = {
        "x": density["y_centers"],
        "y": density["z_centers"],
        "z": density["display_density"].T,
        "colorscale": _plotly_colormap(colormap),
        "opacity": float(opacity),
        "colorbar": {"title": "Normalized intensity" if not log_scale else "log10(Normalized intensity + 1)"},
        "hovertemplate": (
            f"Y=%{{x:.5g}} {density['units']}<br>"
            f"Z=%{{y:.5g}} {density['units']}<br>"
            "Density=%{z:.5g}<extra></extra>"
        ),
    }
    if contour_lines:
        kwargs["contours"] = {"showlabels": True}
    fig.add_trace(trace_cls(**kwargs))
    fig.update_layout(
        title=f"Density Heatmap | peak {density['peak_density']:.4g} rays/bin",
        xaxis_title=f"Screen Y ({density['units']})",
        yaxis_title=f"Screen Z ({density['units']})",
        yaxis=dict(scaleanchor="x"),
        height=560,
    )
    return fig


def plot_hexbin_map(metrics: Dict, bins: int = 80, colormap: str = "magma",
                    log_scale: bool = False, units: str = "mm"):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    data = compute_hexbin_density(metrics, bins=bins, units=units)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    if len(data["x"]) == 0:
        ax.set_title("No valid spot hits available for density map.")
        return fig
    hb = ax.hexbin(
        data["x"],
        data["y"],
        C=data["intensity"],
        reduce_C_function=np.sum,
        gridsize=int(bins),
        cmap=_matplotlib_colormap(colormap),
        bins="log" if log_scale else None,
        mincnt=1,
    )
    fig.colorbar(hb, ax=ax, label="Normalized intensity")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Screen Y ({data['units']})")
    ax.set_ylabel(f"Screen Z ({data['units']})")
    ax.set_title("Hexbin Density Map")
    return fig


def plot_rgb_density(metrics: Dict, bins: int = 300, smoothing: float = 0.0,
                     units: str = "mm"):
    import plotly.graph_objects as go
    data = compute_rgb_density_map(metrics, bins=bins, units=units, smoothing=smoothing)
    fig = go.Figure(go.Image(z=(data["rgb"] * 255).astype(np.uint8).transpose(1, 0, 2)))
    fig.update_layout(
        title="RGB Composite Spot Density",
        xaxis_title=f"Screen Y ({data['units']})",
        yaxis_title=f"Screen Z ({data['units']})",
        height=560,
    )
    return fig
