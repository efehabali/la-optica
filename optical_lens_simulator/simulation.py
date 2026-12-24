"""
Main simulation engine
Orchestrates ray tracing and optical calculations
"""

import numpy as np
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
try:
    from optical_lens_simulator.lens import Lens, LensProperties, create_lens_from_diopter
    from optical_lens_simulator.ray import Ray, RayBundle, RayTracer, RayResult
    from optical_lens_simulator.optics_core import OpticsCore
    from optical_lens_simulator.dispersion import DispersionModel
    from optical_lens_simulator.thin_film import ThinFilmCoating
    from optical_lens_simulator.packet_engine import trace_packets, refract, reflect, ENGINE_VERSION
    from optical_lens_simulator.packet_animation import animation_data
    from optical_lens_simulator.config import LIGHT_COLORS, MEDIUMS, COATINGS, get_medium_refractive_index
    from optical_lens_simulator.density_analysis import compute_density_map, compute_spot_statistics
    from optical_lens_simulator.spot_analysis import (
        compute_airy_disk_radius,
        compute_spot_metrics,
        estimate_aberrations_from_spot,
        find_best_focus_plane_optimized,
        intersect_rays_with_plane,
    )
except ImportError:  # pragma: no cover - direct script fallback
    from lens import Lens, LensProperties, create_lens_from_diopter
    from ray import Ray, RayBundle, RayTracer, RayResult
    from optics_core import OpticsCore
    from dispersion import DispersionModel
    from thin_film import ThinFilmCoating
    from packet_engine import trace_packets, refract, reflect, ENGINE_VERSION
    from packet_animation import animation_data
    from config import LIGHT_COLORS, MEDIUMS, COATINGS, get_medium_refractive_index
    from density_analysis import compute_density_map, compute_spot_statistics
    from spot_analysis import (
        compute_airy_disk_radius,
        compute_spot_metrics,
        estimate_aberrations_from_spot,
        find_best_focus_plane_optimized,
        intersect_rays_with_plane,
    )


@dataclass
class SimulationInput:
    """Input parameters for simulation"""
    # Lens parameters
    lens_type: str
    diopter: float
    material: str
    medium: str
    coating: str
    
    # Light parameters
    wavelength_nm: float  # or color name
    incident_angle_deg: float
    intensity: float
    polarization: str
    ray_count: int = 25
    ray_count_calc: int = None
    ray_count_display: int = 101
    sampling_method: str = "polar_ring"
    high_accuracy_mode: bool = False
    focus_method: str = "minimum RMS focus"
    spot_units: str = "mm"
    beam_width_mm: float = 10.0
    beam_radius_mm: float = 5.0
    diameter_mm: float = 25.0
    center_thickness_mm: float = 5.0
    edge_thickness_mm: float = 2.0
    radius1_mm: float = 40.0
    radius2_mm: float = 40.0
    light_color: str = 'green'
    auto_place_screen_at_focus: bool = True
    screen_position_mm: float = None
    screen_width_mm: float = 40.0
    screen_height_mm: float = 40.0
    auto_screen_size: bool = True
    coating_parameters: Dict = field(default_factory=dict)
    is_aspheric: bool = False
    use_advanced_aspheric_ray_tracing: bool = False
    aspheric_strength: str = "Medium"
    conic_constant_k1: float = 0.0
    conic_constant_k2: float = 0.0
    A4_1: float = 0.0
    A6_1: float = 0.0
    A8_1: float = 0.0
    A10_1: float = 0.0
    A4_2: float = 0.0
    A6_2: float = 0.0
    A8_2: float = 0.0
    A10_2: float = 0.0
    density_colormap: str = "viridis"
    density_smoothing: float = 0.0
    density_opacity: float = 0.95
    density_log_scale: bool = False
    density_contour_lines: bool = False
    density_hexbin_size: int = 80
    density_histogram_bins: int = 300
    density_dtype: str = "float64"
    focus_best_criterion: str = "minimum RMS"
    packet_step_mm: float = 1.0


class OpticalSimulation:
    """Complete optical simulation"""
    
    def __init__(self, simulation_input: SimulationInput):
        """
        Initialize simulation
        
        Args:
            simulation_input: SimulationInput object with all parameters
        """
        self.input = simulation_input
        self.lens = None
        self.ray_bundle = None
        self.results = {}
        
        # Initialize components
        self._setup_lens()
        self._setup_rays()
    
    def _setup_lens(self):
        """Create lens from input parameters"""
        self.lens = create_lens_from_diopter(
            diopter=self.input.diopter,
            lens_type=self.input.lens_type,
            material=self.input.material,
            medium=self.input.medium,
            coating=self.input.coating,
            wavelength_nm=self.input.wavelength_nm,
            diameter_mm=self.input.diameter_mm,
            thickness_mm=self.input.center_thickness_mm,
            center_thickness_mm=self.input.center_thickness_mm,
            edge_thickness_mm=self.input.edge_thickness_mm,
            radius1_mm=self.input.radius1_mm,
            radius2_mm=self.input.radius2_mm,
            is_aspheric=self.input.is_aspheric or self.input.lens_type.startswith('aspheric_'),
            conic_constant_k1=self.input.conic_constant_k1,
            conic_constant_k2=self.input.conic_constant_k2,
            A4_1=self.input.A4_1,
            A6_1=self.input.A6_1,
            A8_1=self.input.A8_1,
            A10_1=self.input.A10_1,
            A4_2=self.input.A4_2,
            A6_2=self.input.A6_2,
            A8_2=self.input.A8_2,
            A10_2=self.input.A10_2
        )
    
    def _setup_rays(self):
        """Create ray bundle from input parameters"""
        # Convert angle to direction vector
        angle_rad = np.radians(self.input.incident_angle_deg)
        direction = np.array([np.sin(angle_rad), 0, np.cos(angle_rad)])
        
        # Ray bundle starts before lens
        start_z = -max(50.0, self.input.diameter_mm * 2.0)
        origin = np.array([0.0, 0.0, start_z])
        
        self.ray_bundle = RayBundle(
            origin=origin,
            direction=direction,
            wavelength_nm=self.input.wavelength_nm,
            intensity=self.input.intensity,
            polarization=self.input.polarization,
            ray_count=self.input.ray_count_calc or self.input.ray_count,
            beam_radius_mm=self.input.beam_radius_mm,
            sampling_method=self.input.sampling_method
        )
    
    def run_simulation(self) -> Dict:
        """
        Run complete simulation
        
        Returns:
            Dictionary with all simulation results
        """
        start_time = time.perf_counter()
        results = {}
        
        # Get lens and material properties
        results['lens_properties'] = self.lens.properties.to_dict()
        results['lens_surfaces'] = self.lens.surfaces
        results['focal_point'] = self.lens.get_focal_point()
        
        # Calculate refractive indices
        n_lens = self.lens.properties.get_refractive_index()
        n_medium = get_medium_refractive_index(self.input.medium)
        
        results['refractive_index_lens'] = n_lens
        results['refractive_index_medium'] = n_medium
        
        # Calculate Fresnel coefficients
        fresnel = OpticsCore.fresnel_coefficients(
            n_medium, n_lens, self.input.incident_angle_deg,
            self.input.polarization
        )
        results['fresnel_coefficients'] = fresnel
        
        coating_effect = self._apply_coating_effect()
        results['coating_effect'] = coating_effect
        fresnel['reflection'] = coating_effect['reflectance']
        fresnel['transmission'] = coating_effect['transmittance']
        fresnel['reflectance'] = coating_effect['reflectance']
        fresnel['transmittance'] = coating_effect['transmittance']
        fresnel['absorptance'] = coating_effect['absorption_loss']
        
        # Critical angle
        critical_angle = OpticsCore.critical_angle(n_lens, n_medium)
        results['critical_angle_deg'] = critical_angle
        
        # critical_angle_deg is the lens -> medium critical angle (light leaving the lens).
        # Light entering a denser medium cannot undergo TIR, so the TIR flag is set
        # from the traced rays below, not from the incidence angle alone.
        
        # Ray tracing results. Screen placement is computed after outgoing rays
        # are known, then outgoing paths are clipped to that screen plane.
        ray_results = self._trace_rays(coating_effect)
        results['screen'] = ray_results['screen']
        if ray_results['screen'].get('focus_method_used') != 'positive_observation_plane':
            results['focal_point'] = (0.0, 0.0, ray_results['screen']['screen_position_mm'])
        results['ray_tracing'] = ray_results['summary']
        results['total_internal_reflection'] = bool(results['ray_tracing'].get('tir_count', 0) > 0)
        results['ray_paths'] = ray_results['paths']
        results['ray_markers'] = ray_results['markers']
        self.packet_trace = ray_results['packet_trace']
        results['spot_diagram'] = ray_results['spot_diagram']
        
        # Optical path analysis
        results['optical_path'] = self._calculate_optical_path()
        
        # Spectral analysis (wavelength dependence)
        results['spectral_analysis'] = self._analyze_spectrum()
        
        # 3D mesh for visualization
        results['3d_mesh'] = self.lens.generate_3d_mesh()
        results['geometry_warnings'] = self.lens.geometry_warnings
        results['packet_animation'] = animation_data(self, results['screen'])
        elapsed_s = time.perf_counter() - start_time
        ray_count_calc = int(self.input.ray_count_calc or self.input.ray_count or 0)
        results['performance'] = {
            'engine': ENGINE_VERSION,
            'computation_time_s': float(elapsed_s),
            'rays_per_second': float(ray_count_calc / elapsed_s) if elapsed_s > 0 else 0.0,
            'ray_count_calc': ray_count_calc,
            'ray_count_display': int(self.input.ray_count_display or 0),
        }
        results['summary_table'] = self._summary_table(results)
        
        # Store full results
        self.results = results
        
        return results
    
    def _apply_coating_effect(self) -> Dict:
        """Apply coating effects to reflection/transmission"""
        coating_type = self.input.coating
        
        return ThinFilmCoating.coating_model(
            coating_type,
            self.input.wavelength_nm,
            self.input.incident_angle_deg,
            self.input.polarization,
            self.input.intensity,
            uv_level=1.0 if self.input.wavelength_nm < 400 else 0.0,
            parameters=self.input.coating_parameters,
            n_substrate=self.lens.properties.get_refractive_index(),
            n_medium=get_medium_refractive_index(self.input.medium)
        )

    def _signed_surface_radii_for_lensmaker(self) -> Tuple[float, float]:
        return self.lens.signed_radii()

    def _focal_length_from_lensmaker(self) -> float:
        try:
            n_lens = self.lens.properties.get_refractive_index()
            n_medium = get_medium_refractive_index(self.input.medium)
            r1, r2 = self._signed_surface_radii_for_lensmaker()
            f = OpticsCore.lensmaker_equation(
                n_lens, n_medium, r1, r2, self.lens.properties.center_thickness_mm
            )
            return float(f)
        except Exception:
            return float(self.lens.properties.focal_length_mm)

    def _focus_from_ray_intersections(self, outgoing_rays: List[Dict]) -> Optional[float]:
        """Least-squares focus along the optical axis from outgoing ray lines."""
        terms_a = []
        terms_b = []
        for item in outgoing_rays:
            p = item['origin']
            d = item['direction']
            if d[2] <= 1e-8:
                continue
            ax = d[0] / d[2]
            ay = d[1] / d[2]
            bx = p[0] - ax * p[2]
            by = p[1] - ay * p[2]
            terms_a.extend([ax, ay])
            terms_b.extend([bx, by])
        if len(terms_a) < 4:
            return None
        a = np.array(terms_a)
        b = np.array(terms_b)
        denom = float(np.sum(a ** 2))
        if denom < 1e-10:
            return None
        z_focus = -float(np.sum(a * b)) / denom
        if not np.isfinite(z_focus):
            return None
        return z_focus

    def find_best_focus_plane_from_rays(self, rays: List[Dict], x_min_mm: float = None,
                                        x_max_mm: float = None, n_samples: int = 1000) -> Dict:
        """
        Find the screen plane with minimum spot RMS for an outgoing ray bundle.

        Public result names use x_mm because the UI labels the optical axis as X.
        Internally, the current simulator stores the optical axis in coordinate
        index 2, so x_scan is applied to ray point[2].
        """
        return find_best_focus_plane_optimized(
            rays,
            x_min_mm=x_min_mm,
            x_max_mm=x_max_mm,
            n_samples=n_samples,
            axis_index=2
        )

    def compute_auto_focus_screen_position(self, outgoing_rays: List[Dict]) -> Dict:
        """
        Choose screen position from minimum spot RMS of outgoing rays.
        """
        back_z = self.lens.properties.center_thickness_mm / 2.0
        cardinal = self.lens.cardinal_properties()
        paraxial_focus_z = cardinal['paraxial_focus_z_mm']
        focal_length_from_diopter = 1000.0 / self.input.diopter if self.input.diopter != 0 else float('inf')
        focal_length_from_lensmaker = self._focal_length_from_lensmaker()
        focus_from_rays = self._focus_from_ray_intersections(outgoing_rays)
        positive_focal = [
            value for value in (focal_length_from_lensmaker, focal_length_from_diopter)
            if np.isfinite(value) and value > 0
        ]
        x_max = max(1000.0, 3.0 * max(positive_focal)) if positive_focal else 1000.0
        focus_scan = self.find_best_focus_plane_from_rays(
            outgoing_rays,
            x_min_mm=self.lens.properties.center_thickness_mm / 2.0 + 0.25,
            x_max_mm=x_max,
            n_samples=320 if self.input.high_accuracy_mode else 180
        )
        best_focus_x = self._select_focus_from_scan(focus_scan)

        selected = best_focus_x
        method = 'optimized_minimum_rms_spot'
        virtual_focus = None

        focus_choice = (self.input.focus_method or "").lower()
        if "paraxial" in focus_choice or "diopter" in focus_choice:
            selected = paraxial_focus_z if np.isfinite(paraxial_focus_z) and paraxial_focus_z > back_z else selected
            method = "paraxial_focus"
        elif "lensmaker" in focus_choice:
            selected = paraxial_focus_z if np.isfinite(paraxial_focus_z) and paraxial_focus_z > back_z else selected
            method = "lensmaker_focus"
        elif "wavelength" in focus_choice:
            method = "wavelength_specific_best_focus"
        elif "polychromatic" in focus_choice:
            method = "polychromatic_best_focus"

        diverging = focus_from_rays is not None and focus_from_rays <= back_z
        afocal = not np.isfinite(cardinal["effective_focal_length_mm"])
        if selected is None or selected <= back_z or diverging or afocal:
            virtual_focus = focus_from_rays
            if virtual_focus is None:
                virtual_focus = focal_length_from_lensmaker if np.isfinite(focal_length_from_lensmaker) else focal_length_from_diopter
            selected = self.input.screen_position_mm if self.input.screen_position_mm is not None else max(50.0, self.input.diameter_mm * 2.0)
            method = 'positive_observation_plane'

        if self.input.screen_position_mm is not None and not self.input.auto_place_screen_at_focus:
            selected = float(self.input.screen_position_mm)
            method = 'manual_override'

        if selected <= back_z:
            selected = back_z + 1.0

        return {
            'screen_position_mm': float(selected),
            'selected_auto_screen_position_mm': float(selected),
            'screen_x_position_mm': float(selected),
            'screen_width_mm': float(self.input.screen_width_mm),
            'screen_height_mm': float(self.input.screen_height_mm),
            'auto_place_screen_at_focus': bool(self.input.auto_place_screen_at_focus),
            **cardinal,
            'target_focal_length_mm': float(focal_length_from_diopter),
            'focal_length_from_diopter_mm': float(focal_length_from_diopter),
            'focal_length_from_lensmaker_mm': float(focal_length_from_lensmaker),
            'focus_from_ray_intersections_mm': focus_from_rays,
            'focus_method_used': method,
            'best_focus_x_mm': focus_scan.get('best_focus_x_mm'),
            'best_focus_rms_radius_mm': focus_scan.get('best_focus_rms_radius_mm'),
            'rays_used_for_focus': focus_scan.get('rays_used_for_focus', 0),
            'rays_rejected_for_focus': focus_scan.get('rays_rejected_for_focus', 0),
            'focus_scan_x_min_mm': focus_scan.get('focus_scan_x_min_mm'),
            'focus_scan_x_max_mm': focus_scan.get('focus_scan_x_max_mm'),
            'focus_scan_curve': focus_scan.get('focus_scan_curve', {}),
            'virtual_focus_position_mm': virtual_focus if virtual_focus is not None and virtual_focus < 0 else None
        }

    def _select_focus_from_scan(self, focus_scan: Dict) -> Optional[float]:
        """Choose a focus position from the scan using the requested criterion."""
        curve = focus_scan.get('focus_scan_curve', {})
        xs = np.asarray(curve.get('screen_position_mm', []), dtype=float)
        if len(xs) == 0:
            return focus_scan.get('best_focus_x_mm')
        criterion = (self.input.focus_best_criterion or "minimum RMS").lower()
        if "rms" in criterion and focus_scan.get('best_focus_x_mm') is not None:
            return float(focus_scan['best_focus_x_mm'])
        if "density" in criterion:
            values = np.asarray(curve.get('peak_density', []), dtype=float)
            if len(values) == len(xs) and np.any(np.isfinite(values)):
                return float(xs[int(np.nanargmax(values))])
        if "ee80" in criterion:
            values = np.asarray(curve.get('ee80_radius_mm', []), dtype=float)
            if len(values) == len(xs) and np.any(np.isfinite(values)):
                return float(xs[int(np.nanargmin(values))])
        if "geometric" in criterion:
            values = np.asarray(curve.get('geometric_radius_mm', []), dtype=float)
            if len(values) == len(xs) and np.any(np.isfinite(values)):
                return float(xs[int(np.nanargmin(values))])
        values = np.asarray(curve.get('rms_radius_mm', []), dtype=float)
        if len(values) == len(xs) and np.any(np.isfinite(values)):
            return float(xs[int(np.nanargmin(values))])
        return focus_scan.get('best_focus_x_mm')
    
    def _find_surface_intersection(self, ray: Ray, surface_num: int, t_min: float, t_max: float):
        """Find ray/sag surface intersection with a sampled bracket and bisection."""
        aperture = self.lens.properties.diameter_mm / 2.0

        def f(t):
            p = ray.get_point_along_ray(t)
            if np.hypot(p[0], p[1]) > aperture:
                return np.nan
            return p[2] - self.lens.surface_z(surface_num, p[0], p[1])

        samples = np.linspace(t_min, t_max, 80)
        prev_t, prev_v = None, None
        for t in samples:
            v = f(t)
            if not np.isfinite(v):
                continue
            if prev_v is not None and prev_v * v <= 0:
                lo, hi = prev_t, t
                for _ in range(28):
                    mid = (lo + hi) / 2.0
                    vm = f(mid)
                    if not np.isfinite(vm):
                        break
                    if prev_v * vm <= 0:
                        hi = mid
                        v = vm
                    else:
                        lo = mid
                        prev_v = vm
                point = ray.get_point_along_ray((lo + hi) / 2.0)
                return point
            prev_t, prev_v = t, v
        return None

    def _angle_between(self, a: np.ndarray, b: np.ndarray) -> float:
        dot = np.clip(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)), -1.0, 1.0)
        angle = float(np.degrees(np.arccos(dot)))
        return min(angle, 180.0 - angle)

    def _screen_intersection(self, origin: np.ndarray, direction: np.ndarray, screen: Dict):
        if abs(direction[2]) < 1e-9:
            return None
        t = (screen['screen_position_mm'] - origin[2]) / direction[2]
        if t <= 1e-6:
            return None
        point = origin + direction * t
        half_w = screen['screen_width_mm'] / 2.0
        half_h = screen['screen_height_mm'] / 2.0
        on_screen = abs(point[0]) <= half_w and abs(point[1]) <= half_h
        return point, on_screen

    def _spot_metrics(self, spots: List[Dict], miss_count: int) -> Dict:
        if not spots:
            return {
                'spots': [],
                'spot_centroid_x_mm': 0.0,
                'spot_centroid_y_mm': 0.0,
                'spot_rms_radius_mm': 0.0,
                'spot_max_radius_mm': 0.0,
                'number_of_rays_hitting_screen': 0,
                'number_of_rays_missing_screen': miss_count,
                'warnings': ['No transmitted rays reached the screen.']
            }
        pts = np.array([[s['x_mm'], s['y_mm']] for s in spots], dtype=float)
        centroid = np.mean(pts, axis=0)
        radii = np.linalg.norm(pts - centroid, axis=1)
        return {
            'spots': spots,
            'spot_centroid_x_mm': float(centroid[0]),
            'spot_centroid_y_mm': float(centroid[1]),
            'spot_rms_radius_mm': float(np.sqrt(np.mean(radii ** 2))),
            'spot_max_radius_mm': float(np.max(radii)),
            'number_of_rays_hitting_screen': len(spots),
            'number_of_rays_missing_screen': miss_count,
            'warnings': [] if miss_count == 0 else [f'{miss_count} ray(s) missed the screen or were lost to TIR.']
        }

    def _trace_rays(self, coating_effect: Dict, rays=None) -> Dict:
        """Advance every bundle on one shared time-stepped surface model."""
        if rays is None:
            rays = self.ray_bundle.get_rays()
        ray_count = len(rays)
        origins0 = np.asarray([ray.origin for ray in rays], dtype=float)
        directions0 = np.asarray([ray.direction for ray in rays], dtype=float)
        wavelengths = np.asarray([ray.wavelength_nm for ray in rays], dtype=float)
        n_lens = self.lens.properties.get_refractive_index()
        n_medium = get_medium_refractive_index(self.input.medium)
        transmission = float(coating_effect['transmittance'])
        intensities = np.asarray([ray.intensity * transmission ** 2 for ray in rays], dtype=float)
        packet_trace = trace_packets(
            self.lens, origins0, directions0, n_medium, n_lens, self.input.packet_step_mm
        )
        p1 = packet_trace['entry']
        p2 = packet_trace['exit']
        outgoing_dirs = packet_trace['outgoing_directions']
        valid_out = packet_trace['valid']
        display_indices = self._display_indices(ray_count)
        valid_out_indices = np.where(valid_out)[0]
        outgoing_segments = [
            {
                'origin': p2[i].astype(float),
                'direction': outgoing_dirs[i].astype(float),
                'wavelength': float(wavelengths[i]),
                'intensity': float(intensities[i]),
                'display': i in display_indices,
                'pupil_x_mm': float(origins0[i, 0]),
                'pupil_y_mm': float(origins0[i, 1]),
                'source_index': int(i),
            }
            for i in valid_out_indices
        ]

        screen = self.compute_auto_focus_screen_position(outgoing_segments)
        p2_valid = p2[valid_out]
        outgoing_valid = outgoing_dirs[valid_out]
        intensities_valid = intensities[valid_out]
        wavelengths_valid = wavelengths[valid_out]
        plane_points, plane_valid = intersect_rays_with_plane(
            p2_valid.astype(float), outgoing_valid.astype(float), screen['screen_position_mm'], axis_index=2
        )
        half_w = screen['screen_width_mm'] / 2.0
        half_h = screen['screen_height_mm'] / 2.0
        within_screen = (
            plane_valid
            & (np.abs(plane_points[:, 0]) <= half_w)
            & (np.abs(plane_points[:, 1]) <= half_h)
        )
        if self.input.auto_screen_size and np.any(plane_valid & ~within_screen):
            valid_pts = plane_points[plane_valid]
            screen['screen_width_mm'] = max(screen['screen_width_mm'], 2.4 * float(np.max(np.abs(valid_pts[:, 0]))), self.input.diameter_mm)
            screen['screen_height_mm'] = max(screen['screen_height_mm'], 2.4 * float(np.max(np.abs(valid_pts[:, 1]))), self.input.diameter_mm)
            half_w = screen['screen_width_mm'] / 2.0
            half_h = screen['screen_height_mm'] / 2.0
            within_screen = (
                plane_valid
                & (np.abs(plane_points[:, 0]) <= half_w)
                & (np.abs(plane_points[:, 1]) <= half_h)
            )

        spot_diagram = compute_spot_metrics(plane_points, within_screen, intensities_valid)
        valid_wavelengths = wavelengths_valid[within_screen]
        for i, spot in enumerate(spot_diagram.get('spots', [])):
            if i < len(valid_wavelengths):
                spot['wavelength'] = float(valid_wavelengths[i])
        spot_diagram['number_of_rays_hitting_screen'] = spot_diagram['number_of_rays_used']
        spot_diagram['number_of_rays_missing_screen'] = ray_count - spot_diagram['number_of_rays_hitting_screen']
        spot_diagram['warnings'] = [] if spot_diagram['number_of_rays_missing_screen'] == 0 else [f"{spot_diagram['number_of_rays_missing_screen']} ray(s) missed the screen or were lost to TIR."]

        airy = compute_airy_disk_radius(
            self.input.wavelength_nm,
            abs(self.lens.properties.effective_focal_length_mm),
            self.input.diameter_mm
        )
        spot_diagram.update(airy)
        airy_radius = airy.get('airy_radius_mm', float('inf'))
        spot_diagram['rms_to_airy_ratio'] = (
            spot_diagram['spot_rms_radius_mm'] / airy_radius
            if airy_radius and np.isfinite(airy_radius) and airy_radius > 0 else float('inf')
        )
        spot_diagram.update(estimate_aberrations_from_spot(plane_points, within_screen))
        density_dtype = np.float32 if str(self.input.density_dtype).lower() == "float32" else np.float64
        spot_diagram.update(compute_spot_statistics(
            spot_diagram,
            bins=self.input.density_histogram_bins,
            units=self.input.spot_units,
            smoothing=self.input.density_smoothing,
            dtype=density_dtype,
        ))
        density_map = compute_density_map(
            spot_diagram,
            bins=self.input.density_histogram_bins,
            units=self.input.spot_units,
            smoothing=self.input.density_smoothing,
            log_scale=self.input.density_log_scale,
            dtype=density_dtype,
        )
        spot_diagram['density_summary'] = {
            'max_density': density_map.get('max_density', 0.0),
            'peak_location': density_map.get('peak_location', (0.0, 0.0)),
            'valid_ray_count': density_map.get('valid_ray_count', 0),
            'density_units': spot_diagram.get('density_units', 'rays/mm^2'),
        }

        valid_indices = np.where(within_screen)[0]
        source_valid_indices = valid_out_indices[valid_indices]
        spot_diagram['ray_fan'] = {
            'pupil_x_mm': origins0[source_valid_indices, 0].astype(float).tolist(),
            'pupil_y_mm': origins0[source_valid_indices, 1].astype(float).tolist(),
            'screen_x_mm': plane_points[within_screen, 0].tolist(),
            'screen_y_mm': plane_points[within_screen, 1].tolist(),
            'wavelength_nm': wavelengths[source_valid_indices].astype(float).tolist(),
        }

        paths = []
        markers = {'surface1': [], 'surface2': [], 'tir': []}
        extent = max(15., self.input.diameter_mm)
        for i in sorted(display_indices):
            if not packet_trace['entry_hit'][i]:
                continue
            def add_path(kind, start, end, intensity):
                paths.append({
                    'kind': kind, 'points': [start.tolist(), end.tolist()],
                    'wavelength': float(wavelengths[i]), 'intensity': float(intensity),
                })
            add_path('incident', origins0[i], p1[i], rays[i].intensity)
            markers['surface1'].append(p1[i].tolist())
            reflected = reflect(directions0[i:i+1], packet_trace['entry_normals'][i:i+1])[0]
            add_path('reflected', p1[i], p1[i] + reflected * extent,
                     rays[i].intensity * coating_effect['reflectance'])
            if packet_trace['tir_entry'][i]:
                markers['tir'].append(p1[i].tolist())
                add_path('tir', p1[i], p1[i] + reflected * extent, rays[i].intensity)
            if not packet_trace['exit_hit'][i]:
                continue
            markers['surface2'].append(p2[i].tolist())
            add_path('inside', p1[i], p2[i], rays[i].intensity * transmission)
            if packet_trace['tir_exit'][i]:
                markers['tir'].append(p2[i].tolist())
                reflected_inside = reflect(packet_trace['inside_directions'][i:i+1], packet_trace['exit_normals'][i:i+1])[0]
                add_path('tir', p2[i], p2[i] + reflected_inside * extent, rays[i].intensity * transmission)
            if valid_out[i] and outgoing_dirs[i, 2] > 1e-12:
                travel = (screen['screen_position_mm'] - p2[i, 2]) / outgoing_dirs[i, 2]
                if travel > 0:
                    add_path('outgoing', p2[i], p2[i] + outgoing_dirs[i] * travel, intensities[i])

        final_angles = np.degrees(np.arctan2(outgoing_dirs[valid_out, 0], outgoing_dirs[valid_out, 2]))
        entry_mask = packet_trace['entry_hit']
        exit_mask = packet_trace['exit_hit']
        angle1 = np.degrees(np.arccos(np.clip(np.abs(np.sum(directions0[entry_mask] * packet_trace['entry_normals'][entry_mask], axis=1)), 0, 1)))
        angle2 = np.degrees(np.arccos(np.clip(np.abs(np.sum(packet_trace['inside_directions'][exit_mask] * packet_trace['exit_normals'][exit_mask], axis=1)), 0, 1)))
        return {
            'paths': paths, 'markers': markers, 'screen': screen,
            'spot_diagram': spot_diagram, 'packet_trace': packet_trace,
            'summary': {
                'engine': ENGINE_VERSION,
                'packet_step_mm': self.input.packet_step_mm,
                'incident_count': ray_count,
                'transmitted_count': int(np.sum(valid_out)),
                'reflected_count': int(np.sum(entry_mask)),
                'tir_count': int(np.sum(packet_trace['tir_entry'] | packet_trace['tir_exit'])),
                'refracted_angle_surface1': float(np.mean(angle1)) if len(angle1) else 0.,
                'refracted_angle_surface2': float(np.mean(angle2)) if len(angle2) else 0.,
                'final_ray_angle': float(np.mean(final_angles)) if len(final_angles) else 0.,
                'fresnel_reflection_avg': coating_effect['reflectance'],
                'fresnel_transmission_avg': coating_effect['transmittance'],
                'number_of_rays_hitting_screen': spot_diagram['number_of_rays_hitting_screen'],
                'number_of_rays_missing_screen': spot_diagram['number_of_rays_missing_screen'],
            },
        }

    def _display_indices(self, ray_count: int) -> set:
        count = min(ray_count, 1000, max(1, int(self.input.ray_count_display or 301)))
        return set(np.linspace(0, max(0, ray_count - 1), count, dtype=int).tolist())

    def _vector_refract(self, directions, normals, n1, n2):
        return refract(directions, normals, n1, n2)

    def _trace_rays_vectorized(self, coating_effect: Dict, rays: List[Ray]) -> Dict:
        """Compatibility entry point for callers using the former batch method."""
        return self._trace_rays(coating_effect, rays)

    def _calculate_optical_path(self) -> Dict:
        """Calculate optical path through system"""
        n_lens = self.lens.properties.get_refractive_index()
        thickness = self.lens.properties.center_thickness_mm
        
        # Optical path length through lens
        opl = n_lens * thickness
        
        # Compared to air path
        air_path = thickness
        
        return {
            'optical_path_length_mm': opl,
            'air_equivalent_path_mm': air_path,
            'optical_thickness': opl / thickness if thickness > 0 else 0,
            # opl and air_path are in mm; wavelength is in nm (1 mm = 1e6 nm).
            'phase_retardation_rad': 2 * np.pi * (opl - air_path) * 1.0e6 / self.input.wavelength_nm
        }

    def _summary_table(self, results: Dict) -> Dict:
        coating = results.get('coating_effect', {})
        ray = results.get('ray_tracing', {})
        focal = results.get('focal_point', [0, 0, 0])
        screen = results.get('screen', {})
        spot = results.get('spot_diagram', {})
        perf = results.get('performance', {})
        target_focal = self.lens.properties.focal_length_mm
        effective_focal = self.lens.properties.effective_focal_length_mm
        target_difference = effective_focal - target_focal if np.isfinite(effective_focal) and np.isfinite(target_focal) else None
        return {
            'engine': perf.get('engine', ENGINE_VERSION),
            'coating_name': coating.get('coating_name', self.input.coating),
            'reflectance': coating.get('reflectance', 0.0),
            'transmittance': coating.get('transmittance', 0.0),
            'absorption_loss': coating.get('absorption_loss', 0.0),
            'refracted_angle_surface1': ray.get('refracted_angle_surface1', 0.0),
            'refracted_angle_surface2': ray.get('refracted_angle_surface2', 0.0),
            'final_ray_angle': ray.get('final_ray_angle', 0.0),
            'focal_length_mm': self.lens.properties.effective_focal_length_mm,
            'target_focal_length_mm': self.lens.properties.focal_length_mm,
            'effective_focal_length_mm': screen.get('effective_focal_length_mm'),
            'back_focal_length_mm': screen.get('back_focal_length_mm'),
            'paraxial_focus_z_mm': screen.get('paraxial_focus_z_mm'),
            'calculated_edge_thickness_mm': self.lens.properties.calculated_edge_thickness_mm,
            'focus_position_mm': focal[2] if focal else 0.0,
            'screen_position_mm': screen.get('screen_position_mm', 0.0),
            'screen_x_position_mm': screen.get('screen_x_position_mm', screen.get('screen_position_mm', 0.0)),
            'focal_length_from_diopter_mm': screen.get('focal_length_from_diopter_mm'),
            'focal_length_from_lensmaker_mm': screen.get('focal_length_from_lensmaker_mm'),
            'focus_from_ray_intersections_mm': screen.get('focus_from_ray_intersections_mm'),
            'selected_auto_screen_position_mm': screen.get('selected_auto_screen_position_mm', screen.get('screen_position_mm', 0.0)),
            'focus_method_used': screen.get('focus_method_used'),
            'best_focus_x_mm': screen.get('best_focus_x_mm'),
            'best_focus_rms_radius_mm': screen.get('best_focus_rms_radius_mm'),
            'rays_used_for_focus': screen.get('rays_used_for_focus'),
            'rays_rejected_for_focus': screen.get('rays_rejected_for_focus'),
            'spot_centroid_x_mm': spot.get('spot_centroid_x_mm', 0.0),
            'spot_centroid_y_mm': spot.get('spot_centroid_y_mm', 0.0),
            'spot_rms_radius_mm': spot.get('spot_rms_radius_mm', 0.0),
            'spot_rms_diameter_mm': spot.get('spot_rms_diameter_mm', 0.0),
            'spot_geo_radius_80_mm': spot.get('spot_geo_radius_80_mm', 0.0),
            'spot_geo_radius_90_mm': spot.get('spot_geo_radius_90_mm', 0.0),
            'spot_geo_radius_95_mm': spot.get('spot_geo_radius_95_mm', 0.0),
            'spot_max_radius_mm': spot.get('spot_max_radius_mm', 0.0),
            'EE50_mm': spot.get('EE50_mm', 0.0),
            'EE80_mm': spot.get('EE80_mm', 0.0),
            'EE90_mm': spot.get('EE90_mm', 0.0),
            'EE95_mm': spot.get('EE95_mm', 0.0),
            'EE50_radius': spot.get('EE50_radius', spot.get('EE50_mm', 0.0)),
            'EE80_radius': spot.get('EE80_radius', spot.get('EE80_mm', 0.0)),
            'EE90_radius': spot.get('EE90_radius', spot.get('EE90_mm', 0.0)),
            'EE95_radius': spot.get('EE95_radius', spot.get('EE95_mm', 0.0)),
            'airy_radius_mm': spot.get('airy_radius_mm'),
            'f_number': spot.get('f_number'),
            'rms_to_airy_ratio': spot.get('rms_to_airy_ratio'),
            'peak_intensity_location': spot.get('peak_intensity_location'),
            'peak_density': spot.get('peak_density'),
            'peak_density_location': spot.get('peak_density_location'),
            'spot_uniformity': spot.get('spot_uniformity'),
            'spot_compactness': spot.get('spot_compactness'),
            'spot_skewness': spot.get('spot_skewness'),
            'spot_kurtosis': spot.get('spot_kurtosis'),
            'intensity_weighted_rms': spot.get('intensity_weighted_rms'),
            'spherical_aberration_estimate': spot.get('spherical_aberration_estimate'),
            'coma_estimate': spot.get('coma_estimate'),
            'astigmatism_estimate': spot.get('astigmatism_estimate'),
            'field_curvature_estimate': spot.get('field_curvature_estimate'),
            'chromatic_focal_shift': spot.get('chromatic_focal_shift'),
            'distortion_estimate': spot.get('distortion_estimate'),
            'effective_focal_length_minus_target_mm': target_difference,
            'focus_error_mm': target_difference,
            'number_of_rays_used': spot.get('number_of_rays_used', 0),
            'number_of_rays_missed': spot.get('number_of_rays_missed', 0),
            'number_of_rays_hitting_screen': spot.get('number_of_rays_hitting_screen', 0),
            'number_of_rays_missing_screen': spot.get('number_of_rays_missing_screen', 0),
            'virtual_focus_position_mm': screen.get('virtual_focus_position_mm'),
            'chromatic_aberration_estimate': float(results.get('spectral_analysis', {}).get('focal_shift_chromatic', 0.0)),
            'ray_count': self.input.ray_count,
            'beam_radius_mm': self.input.beam_radius_mm,
            'computation_time_s': perf.get('computation_time_s'),
            'rays_per_second': perf.get('rays_per_second')
        }
    
    def _analyze_spectrum(self) -> Dict:
        """Analyze spectrum-dependent properties"""
        # Get refractive index across spectrum
        wavelengths = np.array([400, 450, 500, 550, 600, 650, 700])  # Common visible wavelengths
        
        refractive_indices = []
        for wl in wavelengths:
            try:
                try:
                    from optical_lens_simulator.config import get_material_refractive_index
                except ImportError:  # pragma: no cover
                    from config import get_material_refractive_index
                n = get_material_refractive_index(self.lens.properties.material, wl)
                refractive_indices.append(n)
            except:
                refractive_indices.append(np.nan)
        
        return {
            'wavelengths_nm': wavelengths.tolist(),
            'refractive_indices': refractive_indices,
            'dispersion': np.nanmax(refractive_indices) - np.nanmin(refractive_indices),
            'focal_shift_chromatic': self._calculate_chromatic_aberration(wavelengths)
        }
    
    def _calculate_chromatic_aberration(self, wavelengths: np.ndarray) -> float:
        """Largest paraxial effective-focal-length change (mm) over ``wavelengths``.

        The EFL is recomputed from the material's Sellmeier index at each
        wavelength with the same surface radii, thickness and medium, and is
        compared with the EFL at the simulation wavelength.
        """
        try:
            from optical_lens_simulator.config import get_material_refractive_index
            from optical_lens_simulator.paraxial import thick_lens_cardinal
        except ImportError:  # pragma: no cover - direct script fallback
            from config import get_material_refractive_index
            from paraxial import thick_lens_cardinal

        material = self.lens.properties.material
        n_medium = get_medium_refractive_index(self.input.medium)
        r1, r2 = self._signed_surface_radii_for_lensmaker()
        thickness = self.lens.properties.center_thickness_mm

        def efl(wavelength_nm: float) -> float:
            n_lens = get_material_refractive_index(material, float(wavelength_nm))
            return thick_lens_cardinal(n_lens, n_medium, r1, r2, thickness)['effective_focal_length_mm']

        try:
            f_ref = efl(self.input.wavelength_nm)
        except Exception:
            return 0.0
        if not np.isfinite(f_ref):
            return 0.0
        focal_shift_max = 0.0
        for wl in wavelengths:
            if wl == self.input.wavelength_nm:
                continue
            try:
                f_wl = efl(wl)
            except Exception:
                continue
            if np.isfinite(f_wl):
                focal_shift_max = max(focal_shift_max, abs(f_wl - f_ref))
        return float(focal_shift_max)
    
    def get_results(self) -> Dict:
        """Get simulation results"""
        return self.results
    
    def get_visualization_data(self) -> Dict:
        """Get data suitable for visualization"""
        if not self.results:
            self.run_simulation()
        
        return {
            'lens_mesh': self.results.get('3d_mesh', {}),
            'focal_point': self.results.get('focal_point', [0, 0, 0]),
            'ray_bundle': self._get_ray_visualization_data(),
            'lens_properties': self.results.get('lens_properties', {})
        }
    
    def _get_ray_visualization_data(self) -> Dict:
        """Prepare ray data for visualization"""
        rays = self.ray_bundle.get_rays()
        
        ray_data = []
        for i, ray in enumerate(rays):
            ray_data.append({
                'index': i,
                'origin': ray.origin.tolist(),
                'direction': ray.direction.tolist(),
                'wavelength': ray.wavelength_nm,
                'intensity': ray.intensity
            })
        
        return {'rays': ray_data, 'count': len(rays)}
