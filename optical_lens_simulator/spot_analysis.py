"""
High-accuracy spot diagram analysis utilities.

Coordinates use the simulator's internal convention:
- optical axis: coordinate index 2
- spot plane coordinates: coordinate indices 0 and 1

Public field names use x/focus wording because the UI labels the optical axis
as X. The math remains explicit through axis_index parameters.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def generate_pupil_samples(ray_count: int, beam_radius_mm: float,
                           method: str = "polar_ring",
                           seed: int = 7) -> np.ndarray:
    """Return Nx2 pupil offsets inside a circular aperture."""
    n = max(1, int(ray_count))
    radius = float(max(beam_radius_mm, 1e-9))
    method = (method or "polar_ring").lower()
    rng = np.random.default_rng(seed)

    if n == 1:
        return np.array([[0.0, 0.0]])

    if method == "uniform_grid":
        side = int(np.ceil(np.sqrt(n * 4 / np.pi)))
        values = np.linspace(-radius, radius, side)
        xx, yy = np.meshgrid(values, values)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        pts = pts[np.sum(pts ** 2, axis=1) <= radius ** 2]
        if len(pts) < n:
            extra = generate_pupil_samples(n - len(pts), radius, "sobol")
            pts = np.vstack([pts, extra])
        return pts[:n]

    if method == "random":
        theta = rng.uniform(0.0, 2 * np.pi, n)
        rho = radius * np.sqrt(rng.uniform(0.0, 1.0, n))
        return np.column_stack([rho * np.cos(theta), rho * np.sin(theta)])

    if method == "gaussian_beam":
        pts = []
        sigma = radius / 2.0
        while len(pts) < n:
            sample = rng.normal(0.0, sigma, size=(max(n, 256), 2))
            sample = sample[np.sum(sample ** 2, axis=1) <= radius ** 2]
            pts.extend(sample.tolist())
        return np.asarray(pts[:n], dtype=float)

    if method == "sobol":
        try:
            from scipy.stats import qmc
            sampler = qmc.Sobol(d=2, scramble=True, seed=seed)
            m = int(np.ceil(np.log2(n)))
            uv = sampler.random_base2(m)[:n]
        except Exception:
            # Halton-like fallback using low-discrepancy radical inverses.
            def vdc(i, base):
                f = 1.0
                r = 0.0
                while i > 0:
                    f /= base
                    r += f * (i % base)
                    i //= base
                return r
            uv = np.array([[vdc(i + 1, 2), vdc(i + 1, 3)] for i in range(n)])
        theta = 2 * np.pi * uv[:, 0]
        rho = radius * np.sqrt(uv[:, 1])
        return np.column_stack([rho * np.cos(theta), rho * np.sin(theta)])

    # polar/ring default: center + nearly even Fibonacci disk.
    pts = [(0.0, 0.0)]
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(1, n):
        rho = radius * np.sqrt(i / max(1, n - 1))
        theta = i * golden_angle
        pts.append((rho * np.cos(theta), rho * np.sin(theta)))
    return np.asarray(pts, dtype=float)


def intersect_rays_with_plane(origins: np.ndarray, directions: np.ndarray,
                              plane_position_mm: float,
                              axis_index: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Intersect rays with a plane perpendicular to axis_index."""
    origins = np.asarray(origins, dtype=float)
    directions = np.asarray(directions, dtype=float)
    denom = directions[:, axis_index]
    valid = np.abs(denom) > 1e-12
    t = np.full(len(origins), np.nan)
    t[valid] = (plane_position_mm - origins[valid, axis_index]) / denom[valid]
    valid &= t > 0
    points = origins + directions * t[:, None]
    return points, valid


def compute_encircled_energy(x: np.ndarray, y: np.ndarray = None,
                             intensity: np.ndarray = None,
                             samples: int = 256) -> Dict:
    """
    Compute intensity-weighted encircled energy from spot coordinates.

    If y is omitted, x is treated as precomputed radii for backward
    compatibility and centroid is reported as zero.
    """
    warnings = []
    if y is None:
        radii_input = np.asarray(x, dtype=float)
        x = radii_input
        y = np.zeros_like(radii_input)
    else:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

    if intensity is None:
        intensity = np.ones_like(x, dtype=float)
    else:
        intensity = np.asarray(intensity, dtype=float)

    min_len = min(len(x), len(y), len(intensity))
    x = x[:min_len]
    y = y[:min_len]
    intensity = intensity[:min_len]

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(intensity)
        & (intensity > 0)
    )
    x = x[mask]
    y = y[mask]
    intensity = intensity[mask]

    empty_curve = pd.DataFrame({
        "radius_mm": [0.0],
        "encircled_energy_fraction": [0.0],
    })
    if len(x) < 3:
        warnings.append("No valid spot hits found on the screen. Check focus plane, ray directions, or screen size.")
        return {
            "curve": {
                "radius_mm": [0.0],
                "energy_fraction": [0.0],
                "encircled_energy_fraction": [0.0],
            },
            "curve_dataframe": empty_curve,
            "curve_records": empty_curve.to_dict("records"),
            "EE50_mm": 0.0,
            "EE80_mm": 0.0,
            "EE90_mm": 0.0,
            "EE95_mm": 0.0,
            "EE50_radius": 0.0,
            "EE80_radius": 0.0,
            "EE90_radius": 0.0,
            "EE95_radius": 0.0,
            "centroid_x_mm": 0.0,
            "centroid_y_mm": 0.0,
            "warnings": warnings,
        }

    total_i = float(np.sum(intensity))
    if total_i <= 0:
        warnings.append("No positive spot intensity found on the screen.")
        return {
            "curve": {
                "radius_mm": [0.0],
                "energy_fraction": [0.0],
                "encircled_energy_fraction": [0.0],
            },
            "curve_dataframe": empty_curve,
            "curve_records": empty_curve.to_dict("records"),
            "EE50_mm": 0.0,
            "EE80_mm": 0.0,
            "EE90_mm": 0.0,
            "EE95_mm": 0.0,
            "EE50_radius": 0.0,
            "EE80_radius": 0.0,
            "EE90_radius": 0.0,
            "EE95_radius": 0.0,
            "centroid_x_mm": 0.0,
            "centroid_y_mm": 0.0,
            "warnings": warnings,
        }

    cx = float(np.sum(x * intensity) / total_i)
    cy = float(np.sum(y * intensity) / total_i)
    radii = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    order = np.argsort(radii)
    sorted_r = radii[order]
    sorted_i = intensity[order]
    cumulative_energy = np.cumsum(sorted_i) / total_i

    # Include the origin so interpolation and plots never start empty.
    curve_r = np.concatenate([[0.0], sorted_r])
    curve_e = np.concatenate([[0.0], cumulative_energy])
    curve_df = pd.DataFrame({
        "radius_mm": curve_r,
        "encircled_energy_fraction": curve_e,
    })

    def ee_radius(frac):
        return float(np.interp(frac, curve_e, curve_r))

    ee50 = ee_radius(0.50)
    ee80 = ee_radius(0.80)
    ee90 = ee_radius(0.90)
    ee95 = ee_radius(0.95)
    return {
        "curve": {
            "radius_mm": curve_df["radius_mm"].tolist(),
            "energy_fraction": curve_df["encircled_energy_fraction"].tolist(),
            "encircled_energy_fraction": curve_df["encircled_energy_fraction"].tolist(),
        },
        "curve_dataframe": curve_df,
        "curve_records": curve_df.to_dict("records"),
        "EE50_mm": ee50,
        "EE80_mm": ee80,
        "EE90_mm": ee90,
        "EE95_mm": ee95,
        "EE50_radius": ee50,
        "EE80_radius": ee80,
        "EE90_radius": ee90,
        "EE95_radius": ee95,
        "centroid_x_mm": cx,
        "centroid_y_mm": cy,
        "warnings": warnings,
    }


def compute_spot_metrics(points: np.ndarray, valid_mask: Optional[np.ndarray] = None,
                         intensities: Optional[np.ndarray] = None) -> Dict:
    points = np.asarray(points, dtype=float)
    if valid_mask is None:
        valid_mask = np.all(np.isfinite(points), axis=1)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    pts3 = points[valid_mask]
    if len(pts3) == 0:
        return {
            "spots": [],
            "spot_centroid_x_mm": 0.0,
            "spot_centroid_y_mm": 0.0,
            "spot_rms_radius_mm": 0.0,
            "spot_rms_diameter_mm": 0.0,
            "spot_geo_radius_80_mm": 0.0,
            "spot_geo_radius_90_mm": 0.0,
            "spot_geo_radius_95_mm": 0.0,
            "spot_max_radius_mm": 0.0,
            "encircled_energy_curve": {"radius_mm": [], "energy_fraction": []},
            "encircled_energy_curve_records": [{"radius_mm": 0.0, "encircled_energy_fraction": 0.0}],
            "EE50_mm": 0.0,
            "EE80_mm": 0.0,
            "EE90_mm": 0.0,
            "EE95_mm": 0.0,
            "EE50_radius": 0.0,
            "EE80_radius": 0.0,
            "EE90_radius": 0.0,
            "EE95_radius": 0.0,
            "number_of_rays_used": 0,
            "number_of_rays_missed": int(len(points)),
            "warnings": ["No valid spot hits found on the screen. Check focus plane, ray directions, or screen size."],
        }
    spot_intensity = intensities[valid_mask] if intensities is not None else np.ones(len(pts3))
    valid_i = np.isfinite(spot_intensity) & (spot_intensity > 0)
    pts3 = pts3[valid_i]
    spot_intensity = spot_intensity[valid_i]
    if len(pts3) == 0:
        return compute_spot_metrics(np.empty((0, 3)))
    pts = pts3[:, :2]
    ee = compute_encircled_energy(pts[:, 0], pts[:, 1], spot_intensity)
    centroid = np.array([ee["centroid_x_mm"], ee["centroid_y_mm"]])
    radii = np.linalg.norm(pts - centroid, axis=1)
    spots = [
        {
            "x_mm": float(p[0]),
            "y_mm": float(p[1]),
            "spot_y_mm": float(p[0]),
            "spot_z_mm": float(p[1]),
            "z_mm": float(p[2]),
            "intensity": float(spot_intensity[i]),
        }
        for i, p in enumerate(pts3)
    ]
    # Same weights and same centroid as the encircled-energy curve above.
    rms = float(np.sqrt(np.sum(spot_intensity * radii ** 2) / np.sum(spot_intensity)))
    return {
        "spots": spots,
        "spot_centroid_x_mm": float(centroid[0]),
        "spot_centroid_y_mm": float(centroid[1]),
        "spot_centroid_screen_y_mm": float(centroid[0]),
        "spot_centroid_screen_z_mm": float(centroid[1]),
        "spot_rms_radius_mm": rms,
        "spot_rms_diameter_mm": 2.0 * rms,
        "spot_geo_radius_80_mm": ee["EE80_mm"],
        "spot_geo_radius_90_mm": ee["EE90_mm"],
        "spot_geo_radius_95_mm": ee["EE95_mm"],
        "spot_max_radius_mm": float(np.max(radii)),
        "encircled_energy_curve": ee["curve"],
        "encircled_energy_curve_records": ee["curve_records"],
        "EE50_mm": ee["EE50_mm"],
        "EE80_mm": ee["EE80_mm"],
        "EE90_mm": ee["EE90_mm"],
        "EE95_mm": ee["EE95_mm"],
        "EE50_radius": ee["EE50_radius"],
        "EE80_radius": ee["EE80_radius"],
        "EE90_radius": ee["EE90_radius"],
        "EE95_radius": ee["EE95_radius"],
        "warnings": ee.get("warnings", []),
        "number_of_rays_used": int(len(pts3)),
        "number_of_rays_missed": int(len(points) - len(pts3)),
    }


def compute_airy_disk_radius(wavelength_nm: float, focal_length_mm: float,
                             aperture_diameter_mm: float) -> Dict:
    if aperture_diameter_mm <= 0 or not np.isfinite(focal_length_mm):
        return {"f_number": float("inf"), "airy_radius_mm": float("inf")}
    wavelength_mm = wavelength_nm * 1e-6
    f_number = abs(focal_length_mm) / aperture_diameter_mm
    return {
        "f_number": float(f_number),
        "airy_radius_mm": float(1.22 * wavelength_mm * f_number),
    }


def _rms_at_plane(x: float, origins: np.ndarray, directions: np.ndarray,
                  axis_index: int = 2) -> Tuple[float, int]:
    pts, valid = intersect_rays_with_plane(origins, directions, x, axis_index)
    pts = pts[valid]
    if len(pts) < 2:
        return float("inf"), int(len(pts))
    spot = pts[:, :2]
    centroid = np.mean(spot, axis=0)
    radii = np.linalg.norm(spot - centroid, axis=1)
    return float(np.sqrt(np.mean(radii ** 2))), int(len(pts))


def _focus_plane_metrics(x: float, origins: np.ndarray, directions: np.ndarray,
                         axis_index: int = 2) -> Dict:
    pts, valid = intersect_rays_with_plane(origins, directions, x, axis_index)
    pts = pts[valid]
    if len(pts) < 2:
        return {
            "rms_radius_mm": float("inf"),
            "peak_density": 0.0,
            "spot_compactness": 0.0,
            "ee80_radius_mm": float("inf"),
            "geometric_radius_mm": float("inf"),
            "used": int(len(pts)),
        }
    spot = pts[:, :2]
    centroid = np.mean(spot, axis=0)
    radii = np.linalg.norm(spot - centroid, axis=1)
    rms = float(np.sqrt(np.mean(radii ** 2)))
    geo = float(np.max(radii))
    ee80 = float(np.quantile(radii, 0.80))
    compactness = float(1.0 - min(rms / max(geo, 1e-12), 1.0)) if geo > 0 else 1.0
    peak_density = float(len(pts) / max(np.pi * max(rms, 1e-9) ** 2, 1e-12))
    return {
        "rms_radius_mm": rms,
        "peak_density": peak_density,
        "spot_compactness": compactness,
        "ee80_radius_mm": ee80,
        "geometric_radius_mm": geo,
        "used": int(len(pts)),
    }


def find_best_focus_plane_optimized(rays: List[Dict], x_min_mm: float = None,
                                    x_max_mm: float = None, n_samples: int = 220,
                                    axis_index: int = 2) -> Dict:
    origins = np.asarray([r["origin"] for r in rays], dtype=float)
    directions = np.asarray([r["direction"] for r in rays], dtype=float)
    if len(origins) == 0:
        return {"best_focus_x_mm": None, "best_focus_rms_radius_mm": None,
                "rays_used_for_focus": 0, "rays_rejected_for_focus": 0}

    valid_dir = np.abs(directions[:, axis_index]) > 1e-12
    rejected = int(np.sum(~valid_dir))
    origins = origins[valid_dir]
    directions = directions[valid_dir]
    if len(origins) < 2:
        return {"best_focus_x_mm": None, "best_focus_rms_radius_mm": None,
                "rays_used_for_focus": len(origins), "rays_rejected_for_focus": rejected}

    if x_min_mm is None:
        x_min_mm = float(np.nanmax(origins[:, axis_index]) + 0.25)
    if x_max_mm is None:
        x_max_mm = max(1000.0, x_min_mm + 1.0)
    x_min_mm = float(x_min_mm)
    x_max_mm = max(float(x_max_mm), x_min_mm + 1.0)

    coarse_x = np.linspace(x_min_mm, x_max_mm, max(20, int(n_samples)))
    coarse_metrics = [_focus_plane_metrics(x, origins, directions, axis_index) for x in coarse_x]
    coarse = np.asarray([m["rms_radius_mm"] for m in coarse_metrics], dtype=float)
    peak_density = np.asarray([m["peak_density"] for m in coarse_metrics], dtype=float)
    compactness = np.asarray([m["spot_compactness"] for m in coarse_metrics], dtype=float)
    ee80 = np.asarray([m["ee80_radius_mm"] for m in coarse_metrics], dtype=float)
    geometric = np.asarray([m["geometric_radius_mm"] for m in coarse_metrics], dtype=float)
    idx = int(np.nanargmin(coarse))
    best_x = float(coarse_x[idx])

    step = (x_max_mm - x_min_mm) / max(20, int(n_samples) - 1)
    fine_min = max(x_min_mm, best_x - 5 * step)
    fine_max = min(x_max_mm, best_x + 5 * step)
    fine_x = np.linspace(fine_min, fine_max, 160)
    fine = np.array([_rms_at_plane(x, origins, directions, axis_index)[0] for x in fine_x])
    best_x = float(fine_x[int(np.nanargmin(fine))])

    try:
        from scipy.optimize import minimize_scalar
        result = minimize_scalar(
            lambda x: _rms_at_plane(x, origins, directions, axis_index)[0],
            bounds=(fine_min, fine_max),
            method="bounded",
            options={"xatol": 1e-5},
        )
        if result.success and np.isfinite(result.fun):
            best_x = float(result.x)
    except Exception:
        pass

    best_rms, used = _rms_at_plane(best_x, origins, directions, axis_index)
    return {
        "best_focus_x_mm": best_x,
        "best_focus_rms_radius_mm": best_rms,
        "rays_used_for_focus": used,
        "rays_rejected_for_focus": rejected + (len(origins) - used),
        "focus_scan_x_min_mm": x_min_mm,
        "focus_scan_x_max_mm": x_max_mm,
        "focus_scan_curve": {
            "screen_position_mm": coarse_x.tolist(),
            "rms_radius_mm": coarse.tolist(),
            "peak_density": peak_density.tolist(),
            "spot_compactness": compactness.tolist(),
            "ee80_radius_mm": ee80.tolist(),
            "geometric_radius_mm": geometric.tolist(),
        },
    }


def estimate_aberrations_from_spot(points: np.ndarray, valid_mask: Optional[np.ndarray] = None,
                                   wavelengths: Optional[np.ndarray] = None,
                                   focus_positions: Optional[Dict] = None) -> Dict:
    """Spot-shape statistics of a ray spot, in mm.

    These values are spot statistics, not aberration coefficients. The legacy
    ``*_estimate`` keys are kept unchanged for existing callers; the
    ``spot_*`` keys carry the same numbers under names that say what they are:

    - ``spot_centroid_offset_mm``    |centroid| (legacy ``coma_estimate``)
    - ``spot_elongation_mm``         |sigma_max - sigma_min| (legacy ``astigmatism_estimate``)
    - ``spot_halo_width_mm``         q95 - q50 of radius (legacy ``spherical_aberration_estimate``)
    - ``spot_radius_variance_mm2``   variance of radius (legacy ``field_curvature_estimate``)
    - ``spot_decenter_ratio``        |centroid| / q95 of radius (legacy ``distortion_estimate``)
    """
    if valid_mask is None:
        valid_mask = np.all(np.isfinite(points), axis=1)
    pts = np.asarray(points, dtype=float)[valid_mask]
    if len(pts) < 3:
        return {
            "spherical_aberration_estimate": 0.0,
            "coma_estimate": 0.0,
            "astigmatism_estimate": 0.0,
            "field_curvature_estimate": 0.0,
            "chromatic_focal_shift": 0.0,
            "distortion_estimate": 0.0,
            "spot_centroid_offset_mm": 0.0,
            "spot_elongation_mm": 0.0,
            "spot_halo_width_mm": 0.0,
            "spot_radius_variance_mm2": 0.0,
            "spot_decenter_ratio": 0.0,
        }
    xy = pts[:, :2]
    centroid = np.mean(xy, axis=0)
    centered = xy - centroid
    radii = np.linalg.norm(centered, axis=1)
    cov = np.cov(centered.T)
    eig = np.linalg.eigvalsh(cov)
    coma = float(np.linalg.norm(centroid))
    astig = float(abs(math.sqrt(max(eig[-1], 0.0)) - math.sqrt(max(eig[0], 0.0))))
    spherical = float(np.quantile(radii, 0.95) - np.quantile(radii, 0.50))
    distortion = float(np.linalg.norm(centroid) / max(np.quantile(radii, 0.95), 1e-9))
    chromatic = 0.0
    if focus_positions:
        vals = [v for v in focus_positions.values() if v is not None and np.isfinite(v)]
        chromatic = float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0
    return {
        "spherical_aberration_estimate": spherical,
        "coma_estimate": coma,
        "astigmatism_estimate": astig,
        "field_curvature_estimate": float(np.var(radii)),
        "chromatic_focal_shift": chromatic,
        "distortion_estimate": distortion,
        "spot_centroid_offset_mm": coma,
        "spot_elongation_mm": astig,
        "spot_halo_width_mm": spherical,
        "spot_radius_variance_mm2": float(np.var(radii)),
        "spot_decenter_ratio": distortion,
    }


def plot_spot_diagram(metrics: Dict, units: str = "mm", density_mode: bool = False,
                      show_rms_circle: bool = True, show_EE80_circle: bool = True,
                      show_EE90_circle: bool = True, show_Airy_disk: bool = True,
                      airy_radius_mm: float = None, title: str = "Spot Diagram"):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    spots = metrics.get("spots", [])
    scale = 1000.0 if units == "µm" else 1.0
    label = "µm" if units == "µm" else "mm"
    x = np.array([s["x_mm"] for s in spots]) * scale
    y = np.array([s["y_mm"] for s in spots]) * scale
    fig, ax = plt.subplots(figsize=(6, 6))
    if len(x):
        if density_mode:
            ax.hexbin(x, y, gridsize=45, cmap="viridis", mincnt=1)
        else:
            alpha = min(0.75, max(0.04, 500 / max(len(x), 1)))
            ax.scatter(x, y, s=5, alpha=alpha)
    cx = metrics.get("spot_centroid_x_mm", 0.0) * scale
    cy = metrics.get("spot_centroid_y_mm", 0.0) * scale
    ax.scatter([cx], [cy], marker="+", s=120, c="red", label="Centroid")
    circles = []
    if show_rms_circle:
        circles.append(("RMS", metrics.get("spot_rms_radius_mm", 0.0), "red"))
    if show_EE80_circle:
        circles.append(("EE80", metrics.get("EE80_mm", 0.0), "orange"))
    if show_EE90_circle:
        circles.append(("EE90", metrics.get("EE90_mm", 0.0), "purple"))
    if show_Airy_disk and airy_radius_mm is not None and np.isfinite(airy_radius_mm):
        circles.append(("Airy", airy_radius_mm, "green"))
    for name, radius, color in circles:
        patch = plt.Circle((cx, cy), radius * scale, fill=False, color=color, label=name)
        ax.add_patch(patch)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Screen X ({label})")
    ax.set_ylabel(f"Screen Y ({label})")
    ax.set_title(title)
    ax.legend(loc="best")
    return fig


def plot_encircled_energy(metrics: Dict):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    curve = metrics.get("encircled_energy_curve", {})
    energy = curve.get("encircled_energy_fraction", curve.get("energy_fraction", []))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve.get("radius_mm", [0.0]), energy or [0.0], linewidth=2)
    ax.set_xlabel("Radius (mm)")
    ax.set_ylabel("Encircled energy fraction")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.set_title("Encircled Energy")
    return fig


def _spot_arrays(metrics: Dict, units: str = "mm"):
    spots = metrics.get("spots", [])
    scale = 1000.0 if units in ("µm", "um", "Âµm") else 1.0
    x = np.asarray([s.get("x_mm", np.nan) for s in spots], dtype=float) * scale
    y = np.asarray([s.get("y_mm", np.nan) for s in spots], dtype=float) * scale
    intensity = np.asarray([s.get("intensity", 1.0) for s in spots], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(intensity) & (intensity > 0)
    x = x[mask]
    y = y[mask]
    intensity = intensity[mask]
    cx = np.average(x, weights=intensity) if len(x) else 0.0
    cy = np.average(y, weights=intensity) if len(y) else 0.0
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    label = "µm" if units in ("µm", "um", "Âµm") else "mm"
    return x, y, r, intensity, label


def plot_spot_density_map(metrics: Dict, bins: int = 80, log_density: bool = False,
                          units: str = "mm"):
    """Interactive Plotly density heatmap with spot hover data."""
    import plotly.graph_objects as go
    x, y, r, intensity, label = _spot_arrays(metrics, units)
    fig = go.Figure()
    if len(x) == 0:
        fig.update_layout(title="Spot Density Map - no valid spot hits")
        return fig
    fig.add_trace(go.Histogram2d(
        x=x,
        y=y,
        nbinsx=int(bins),
        nbinsy=int(bins),
        colorscale="Viridis",
        histfunc="sum",
        z=np.log10(intensity + 1e-12) if log_density else intensity,
        colorbar=dict(title="log intensity" if log_density else "intensity"),
        hovertemplate=f"x=%{{x:.4g}} {label}<br>y=%{{y:.4g}} {label}<br>density=%{{z:.4g}}<extra></extra>",
    ))
    # Sparse overlay for per-ray hover. Limit keeps browser responsive.
    step = max(1, len(x) // 1500)
    fig.add_trace(go.Scattergl(
        x=x[::step],
        y=y[::step],
        mode="markers",
        marker=dict(size=3, color="rgba(255,255,255,0.35)"),
        customdata=np.column_stack([r[::step], intensity[::step]]),
        hovertemplate=(
            f"x=%{{x:.5g}} {label}<br>"
            f"y=%{{y:.5g}} {label}<br>"
            f"radius=%{{customdata[0]:.5g}} {label}<br>"
            "intensity=%{customdata[1]:.5g}<extra></extra>"
        ),
        name="spot samples",
    ))
    fig.update_layout(
        title="Spot Density Map",
        xaxis_title=f"Screen X ({label})",
        yaxis_title=f"Screen Y ({label})",
        yaxis=dict(scaleanchor="x"),
        height=520,
    )
    return fig


def plot_spot_hexbin(metrics: Dict, bins: int = 80, log_density: bool = False,
                     units: str = "mm"):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    x, y, _r, intensity, label = _spot_arrays(metrics, units)
    fig, ax = plt.subplots(figsize=(6, 6))
    if len(x) == 0:
        ax.set_title("Spot Hexbin - no valid spot hits")
        return fig
    hb = ax.hexbin(
        x,
        y,
        C=intensity,
        reduce_C_function=np.sum,
        gridsize=int(bins),
        cmap="magma",
        bins="log" if log_density else None,
        mincnt=1,
    )
    fig.colorbar(hb, ax=ax, label="log intensity" if log_density else "intensity")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Screen X ({label})")
    ax.set_ylabel(f"Screen Y ({label})")
    ax.set_title("Spot Hexbin Map")
    return fig


def plot_spot_2d_histogram(metrics: Dict, bins: int = 80, log_density: bool = False,
                           units: str = "mm"):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    x, y, r, intensity, label = _spot_arrays(metrics, units)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    if len(x) == 0:
        for ax in axes.ravel():
            ax.set_axis_off()
        axes[0, 0].set_title("No valid spot hits found")
        return fig

    hist_kwargs = dict(bins=int(bins), alpha=0.85)
    axes[0, 0].hist(x, weights=intensity, **hist_kwargs)
    axes[0, 0].set_title("X spot histogram")
    axes[0, 0].set_xlabel(f"X ({label})")

    axes[0, 1].hist(y, weights=intensity, **hist_kwargs)
    axes[0, 1].set_title("Y spot histogram")
    axes[0, 1].set_xlabel(f"Y ({label})")

    axes[1, 0].hist(r, **hist_kwargs)
    axes[1, 0].set_title("Radial distance histogram")
    axes[1, 0].set_xlabel(f"Radius ({label})")

    axes[1, 1].hist(r, weights=intensity, **hist_kwargs)
    axes[1, 1].set_title("Intensity-weighted radial histogram")
    axes[1, 1].set_xlabel(f"Radius ({label})")

    if log_density:
        for ax in axes.ravel():
            ax.set_yscale("log")
    fig.tight_layout()
    return fig
