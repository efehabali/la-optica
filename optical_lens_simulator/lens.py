"""
Lens geometry and properties module
Handles lens creation, surface calculations, and 3D mesh generation
"""

import numpy as np  # type: ignore[import]
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
try:
    from optical_lens_simulator.config import (
        MATERIALS, LENS_TYPES, DEFAULT_LENS_DIAMETER,
        DEFAULT_LENS_THICKNESS, DEFAULT_SAMPLE_POINTS,
        get_material_refractive_index, get_medium_refractive_index, diopter_to_focal_length
    )
    from optical_lens_simulator.aspheric import aspheric_sag
    from optical_lens_simulator.paraxial import thick_lens_cardinal
except ImportError:  # pragma: no cover - direct script fallback
    from config import (
        MATERIALS, LENS_TYPES, DEFAULT_LENS_DIAMETER,
        DEFAULT_LENS_THICKNESS, DEFAULT_SAMPLE_POINTS,
        get_material_refractive_index, get_medium_refractive_index, diopter_to_focal_length
    )
    from aspheric import aspheric_sag
    from paraxial import thick_lens_cardinal


@dataclass
class LensProperties:
    """Container for lens properties"""
    lens_type: str  # biconvex, biconcave, plano_convex, plano_concave, meniscus
    focal_length_mm: float  # Focal length in mm
    material: str  # Material name
    surrounding_medium: str  # Surrounding medium
    diameter_mm: float  # Lens diameter in mm
    thickness_mm: float  # Lens thickness in mm
    center_thickness_mm: float
    edge_thickness_mm: float
    radius1_mm: float
    radius2_mm: float
    coating: str  # Coating type
    wavelength_nm: float  # Reference wavelength
    is_aspheric: bool = False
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
    calculated_edge_thickness_mm: float = None
    effective_focal_length_mm: float = None
    back_focal_length_mm: float = None
    calculated_radius1_mm: float = None
    calculated_radius2_mm: float = None
    
    def get_refractive_index(self) -> float:
        """Get refractive index for this lens"""
        return get_material_refractive_index(self.material, self.wavelength_nm)
    
    def get_diopter(self) -> float:
        """Get diopter value"""
        if self.focal_length_mm == 0:
            return float('inf')
        return 1000.0 / self.focal_length_mm
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        values = {
            'lens_type': self.lens_type,
            'focal_length_mm': self.focal_length_mm,
            'diopter': self.get_diopter(),
            'material': self.material,
            'surrounding_medium': self.surrounding_medium,
            'diameter_mm': self.diameter_mm,
            'thickness_mm': self.thickness_mm,
            'center_thickness_mm': self.center_thickness_mm,
            'edge_thickness_mm': self.calculated_edge_thickness_mm if self.calculated_edge_thickness_mm is not None else self.edge_thickness_mm,
            'requested_edge_thickness_mm': self.edge_thickness_mm,
            'target_focal_length_mm': self.focal_length_mm,
            'effective_focal_length_mm': self.effective_focal_length_mm,
            'back_focal_length_mm': self.back_focal_length_mm,
            'radius1_mm': self.radius1_mm,
            'calculated_radius1_mm': self.calculated_radius1_mm,
            'calculated_radius2_mm': self.calculated_radius2_mm,
            'radius2_mm': self.radius2_mm,
            'coating': self.coating,
            'wavelength_nm': self.wavelength_nm,
            'refractive_index': self.get_refractive_index(),
            'is_aspheric': self.is_aspheric,
            'conic_constant_k1': self.conic_constant_k1,
            'conic_constant_k2': self.conic_constant_k2,
            'A4_1': self.A4_1,
            'A6_1': self.A6_1,
            'A8_1': self.A8_1,
            'A10_1': self.A10_1,
            'A4_2': self.A4_2,
            'A6_2': self.A6_2,
            'A8_2': self.A8_2,
            'A10_2': self.A10_2
        }

        return {key: None if isinstance(value, float) and not np.isfinite(value) else value
                for key, value in values.items()}


class Lens:
    """
    Optical lens class with geometry and properties
    """
    
    def __init__(self, properties: LensProperties):
        """
        Initialize lens
        
        Args:
            properties: LensProperties object
        """
        self.properties = properties
        self.surfaces = {}  # Will store surface parameters
        self.geometry_warnings = []
        self._compute_surface_parameters()
        self._validate_geometry()
    
    def _compute_surface_parameters(self):
        """Resolve requested surface radii, using target power when radii are automatic."""
        p = self.properties
        shape = p.lens_type.replace('aspheric_', '')
        sides = {
            'biconvex': ('convex', 'convex'),
            'biconcave': ('concave', 'concave'),
            'plano_convex': ('convex', 'flat'),
            'plano_concave': ('flat', 'concave'),
            'meniscus': ('convex', 'concave'),
        }
        side1, side2 = sides[shape]
        n_relative = p.get_refractive_index() / get_medium_refractive_index(p.surrounding_medium)
        sign1 = {'convex': 1., 'concave': -1., 'flat': 0.}[side1]
        sign2 = {'convex': -1., 'concave': 1., 'flat': 0.}[side2]
        ratio2 = 2. if shape == 'meniscus' else 1.
        target_power = 1. / p.focal_length_mm if np.isfinite(p.focal_length_mm) and p.focal_length_mm else 0.
        linear = (n_relative - 1.) * (sign1 - sign2 / ratio2)
        quadratic = (n_relative - 1.) ** 2 * p.center_thickness_mm / n_relative * sign1 * sign2 / ratio2
        radius = float('inf')
        if abs(target_power) > 1e-15 and abs(linear) > 1e-15:
            discriminant = linear ** 2 + 4 * target_power * quadratic
            if discriminant >= 0:
                candidate = (linear + np.copysign(np.sqrt(discriminant), linear)) / (2 * target_power)
                if candidate > 0:
                    radius = float(candidate)
        radii = [p.radius1_mm, p.radius2_mm]
        automatic = [radius, radius * ratio2]
        missing = [index for index, (value, side) in enumerate(zip(radii, (side1, side2))) if value <= 0 and side != 'flat']
        if len(missing) > 1 and target_power and not np.isfinite(radius):
            raise ValueError('Target power is incompatible with the automatic radii for this lens type and medium.')
        if len(missing) == 1:
            unknown = missing[0]
            known = 1 - unknown
            known_sign = (sign1, sign2)[known]
            known_curvature = known_sign / radii[known] if radii[known] > 0 and known_sign else 0.
            q = n_relative - 1.
            coupling = q ** 2 * p.center_thickness_mm / n_relative
            numerator = target_power + q * known_curvature if unknown == 0 else target_power - q * known_curvature
            denominator = q + coupling * known_curvature if unknown == 0 else -q + coupling * known_curvature
            if abs(denominator) < 1e-15:
                raise ValueError('The target power has no unique automatic radius for these inputs.')
            curvature = numerator / denominator
            if abs(curvature) > 1e-15 and np.sign(curvature) != np.sign((sign1, sign2)[unknown]):
                raise ValueError('The target power requires a different surface type for the automatic radius.')
            automatic[unknown] = abs(1. / curvature) if abs(curvature) > 1e-15 else float('inf')
        resolved = []
        for requested, fallback, side in zip(radii, automatic, (side1, side2)):
            resolved.append(float('inf') if side == 'flat' else float(requested) if requested > 0 else fallback)
        self.surfaces = {'R1': resolved[0], 'R2': resolved[1], 'side1': side1, 'side2': side2}

    def signed_radii(self):
        signs1 = {'convex': 1., 'concave': -1., 'flat': 0.}
        signs2 = {'convex': -1., 'concave': 1., 'flat': 0.}
        values = []
        for number, signs in ((1, signs1), (2, signs2)):
            side = self.surfaces[f'side{number}']
            radius = self.surfaces[f'R{number}']
            values.append(signs[side] * radius if side != 'flat' else float('inf'))
        return tuple(values)

    def cardinal_properties(self):
        r1, r2 = self.signed_radii()
        return thick_lens_cardinal(self.properties.get_refractive_index(),
                                  get_medium_refractive_index(self.properties.surrounding_medium),
                                  r1, r2, self.properties.center_thickness_mm)

    def _validate_geometry(self):
        p = self.properties
        if p.diameter_mm <= 0 or p.center_thickness_mm <= 0:
            raise ValueError('Lens diameter and center thickness must be positive.')
        aperture = p.diameter_mm / 2.
        for number in (1, 2):
            radius = self.surfaces[f'R{number}']
            if np.isfinite(radius) and radius <= aperture:
                raise ValueError(f'R{number} must exceed the aperture radius ({aperture:g} mm).')
            k = getattr(p, f'conic_constant_k{number}') if p.is_aspheric else 0.
            if np.isfinite(radius) and 1 - (1 + k) * (aperture / radius) ** 2 <= 0:
                raise ValueError(f'Surface {number} has no real sag over the selected aperture.')
        radial = np.linspace(0., aperture, 1025)
        front, back = self._surface_profiles(radial)
        if not np.all(np.isfinite(front)) or not np.all(np.isfinite(back)):
            raise ValueError('Lens surface coordinates must be finite.')
        if np.min(back - front) <= 0:
            raise ValueError('The lens surfaces intersect. Increase center thickness, reduce diameter, or increase radii.')
        p.calculated_edge_thickness_mm = float(back[-1] - front[-1])
        p.calculated_radius1_mm = self.surfaces['R1']
        p.calculated_radius2_mm = self.surfaces['R2']
        cardinal = self.cardinal_properties()
        p.effective_focal_length_mm = cardinal['effective_focal_length_mm']
        p.back_focal_length_mm = cardinal['back_focal_length_mm']

    def _surface_sag(self, r, surface):
        radius = self.surfaces[f'R{surface}']
        if self.surfaces[f'side{surface}'] == 'flat':
            return np.zeros_like(r, dtype=float)
        if self.properties.is_aspheric:
            p = self.properties
            return aspheric_sag(r, radius, getattr(p, f'conic_constant_k{surface}'),
                                getattr(p, f'A4_{surface}'), getattr(p, f'A6_{surface}'),
                                getattr(p, f'A8_{surface}'), getattr(p, f'A10_{surface}'))
        if not np.isfinite(radius):
            return np.zeros_like(r, dtype=float)
        # Rational form avoids subtracting almost equal numbers near the axis.
        return r ** 2 / (radius + np.sqrt(np.maximum(radius ** 2 - r ** 2, 0.)))

    def _surface_profiles(self, r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Physical sag in mm, with each vertex at +/- center_thickness/2."""
        r = np.asarray(r, dtype=float)
        half_thickness = self.properties.center_thickness_mm / 2.
        sign1 = {'convex': 1., 'concave': -1., 'flat': 0.}[self.surfaces['side1']]
        sign2 = {'convex': -1., 'concave': 1., 'flat': 0.}[self.surfaces['side2']]
        return (-half_thickness + sign1 * self._surface_sag(r, 1),
                half_thickness + sign2 * self._surface_sag(r, 2))

    def surface_z(self, surface_num: int, x: float, y: float) -> float:
        r = np.sqrt(x * x + y * y)
        if r > self.properties.diameter_mm / 2.0:
            return np.nan
        z_front, z_back = self._surface_profiles(np.array([r]))
        return float(z_front[0] if surface_num == 1 else z_back[0])

    def surface_normal(self, surface_num: int, x: float, y: float) -> np.ndarray:
        return self.surface_normals(surface_num, np.array([[x, y, 0.]]))[0]

    def surface_normals(self, surface_num, points):
        r = np.hypot(points[:, 0], points[:, 1])
        radius = self.surfaces[f'R{surface_num}']
        side = self.surfaces[f'side{surface_num}']
        slope = np.zeros_like(r)
        if side != 'flat':
            p = self.properties
            k = getattr(p, f'conic_constant_k{surface_num}') if p.is_aspheric else 0.
            if np.isfinite(radius):
                slope = r / radius / np.sqrt(np.maximum(1 - (1 + k) * (r / radius) ** 2, 1e-30))
            if p.is_aspheric:
                for order in (4, 6, 8, 10):
                    slope += order * getattr(p, f'A{order}_{surface_num}') * r ** (order - 1)
        sign = ({'convex': 1., 'concave': -1., 'flat': 0.} if surface_num == 1
                else {'convex': -1., 'concave': 1., 'flat': 0.})[side]
        radial_slope = np.divide(sign * slope, r, out=np.zeros_like(r), where=r > 0)
        normal = np.column_stack([-radial_slope * points[:, 0], -radial_slope * points[:, 1], np.ones(len(r))])
        if surface_num == 1:
            normal = -normal
        return normal / np.linalg.norm(normal, axis=1, keepdims=True)
    
    def get_surface_height(self, surface_num: int, radius: float, diameter: float, 
                          is_concave: bool = False) -> callable:
        """
        Generate surface height function for a spherical surface
        
        Args:
            surface_num: 1 or 2
            radius: Radius of curvature
            diameter: Lens diameter
            is_concave: Whether surface is concave
        
        Returns:
            Function that computes height at distance r from center
        """
        if radius == float('inf'):
            # Flat surface
            return lambda r: np.zeros_like(r)
        
        sign = -1 if is_concave else 1
        
        def height(r):
            """Compute sagitta (height) of spherical surface"""
            if np.isscalar(r):
                if r > diameter / 2:
                    return np.nan
                return sign * (radius - np.sqrt(radius**2 - r**2))
            else:
                result = np.zeros_like(r, dtype=float)
                valid = r <= diameter / 2
                result[valid] = sign * (radius - np.sqrt(radius**2 - r[valid]**2))
                result[~valid] = np.nan
                return result
        
        return height
    
    def generate_3d_mesh(self, samples: int = DEFAULT_SAMPLE_POINTS) -> Dict:
        """
        Generate 3D mesh of lens for visualization
        
        Args:
            samples: Number of samples in each direction
        
        Returns:
            Dictionary with mesh data (x, y, z for both surfaces)
        """
        radius_mm = self.properties.diameter_mm / 2
        
        # Create grid
        u = np.linspace(0, 2 * np.pi, samples)
        r = np.linspace(0, radius_mm, samples)
        R, Theta = np.meshgrid(r, u)
        X = R * np.cos(Theta)
        Y = R * np.sin(Theta)
        
        Z1, Z2 = self._surface_profiles(R)
        
        return {
            'surface1': {'X': X, 'Y': Y, 'Z': Z1},
            'surface2': {'X': X, 'Y': Y, 'Z': Z2},
            'front_surface': {'side': self.surfaces['side1'], 'R': self.surfaces['R1']},
            'back_surface': {'side': self.surfaces['side2'], 'R': self.surfaces['R2']},
            'diameter_mm': self.properties.diameter_mm,
            'center_thickness_mm': self.properties.center_thickness_mm,
            'edge_thickness_mm': self.properties.calculated_edge_thickness_mm,
            'geometry_warnings': self.geometry_warnings,
            'is_aspheric': self.properties.is_aspheric
        }
    
    def get_focal_point(self) -> Tuple[float, float, float]:
        """
        Get focal point position (x, y, z)
        Assuming lens is centered at origin, looking along z-axis
        
        Returns:
            Coordinates of focal point (mm)
        """
        return (0., 0., self.cardinal_properties()['paraxial_focus_z_mm'])

    def get_front_surface_info(self) -> Dict:
        """Get information about front surface"""
        return {
            'type': self.surfaces['side1'],
            'radius': self.surfaces['R1'],
            'normal_direction': 1 if self.surfaces['side1'] == 'convex' else -1
        }
    
    def get_back_surface_info(self) -> Dict:
        """Get information about back surface"""
        return {
            'type': self.surfaces['side2'],
            'radius': self.surfaces['R2'],
            'normal_direction': -1 if self.surfaces['side2'] == 'convex' else 1
        }


def create_lens_from_diopter(
    diopter: float,
    lens_type: str = 'biconvex',
    material: str = 'BK7',
    medium: str = 'air',
    coating: str = 'uncoated',
    wavelength_nm: float = 589,
    diameter_mm: float = DEFAULT_LENS_DIAMETER,
    thickness_mm: float = DEFAULT_LENS_THICKNESS,
    center_thickness_mm: float = None,
    edge_thickness_mm: float = None,
    radius1_mm: float = None,
    radius2_mm: float = None,
    is_aspheric: bool = False,
    conic_constant_k1: float = 0.0,
    conic_constant_k2: float = 0.0,
    A4_1: float = 0.0,
    A6_1: float = 0.0,
    A8_1: float = 0.0,
    A10_1: float = 0.0,
    A4_2: float = 0.0,
    A6_2: float = 0.0,
    A8_2: float = 0.0,
    A10_2: float = 0.0
) -> Lens:
    """
    Create lens from diopter value
    
    Args:
        diopter: Lens power in diopter
        lens_type: Type of lens
        material: Material name
        medium: Surrounding medium
        coating: Coating type
        wavelength_nm: Reference wavelength in nm
        diameter_mm: Lens diameter in mm
        thickness_mm: Lens thickness in mm
    
    Returns:
        Lens object
    """
    focal_length_mm = diopter_to_focal_length(diopter)
    center_thickness_mm = center_thickness_mm if center_thickness_mm is not None else thickness_mm
    if edge_thickness_mm is None:
        edge_thickness_mm = max(0.5, thickness_mm * 0.45 if lens_type in ('biconvex', 'plano_convex', 'meniscus') else thickness_mm * 1.6)
    
    props = LensProperties(
        lens_type=lens_type,
        focal_length_mm=focal_length_mm,
        material=material,
        surrounding_medium=medium,
        diameter_mm=diameter_mm,
        thickness_mm=center_thickness_mm,
        center_thickness_mm=center_thickness_mm,
        edge_thickness_mm=edge_thickness_mm,
        radius1_mm=radius1_mm or 0.0,
        radius2_mm=radius2_mm or 0.0,
        coating=coating,
        wavelength_nm=wavelength_nm,
        is_aspheric=bool(is_aspheric or lens_type.startswith('aspheric_')),
        conic_constant_k1=conic_constant_k1,
        conic_constant_k2=conic_constant_k2,
        A4_1=A4_1,
        A6_1=A6_1,
        A8_1=A8_1,
        A10_1=A10_1,
        A4_2=A4_2,
        A6_2=A6_2,
        A8_2=A8_2,
        A10_2=A10_2
    )
    
    return Lens(props)
