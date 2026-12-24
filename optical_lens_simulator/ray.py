"""
Ray representation and propagation module
Handles ray tracing through optical systems
"""

import numpy as np
try:
    from optical_lens_simulator.native_bridge import native as _native
except ImportError:  # Direct ``streamlit run path/to/app_streamlit.py`` mode
    from native_bridge import native as _native
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
try:
    from optical_lens_simulator.spot_analysis import generate_pupil_samples
except ImportError:  # pragma: no cover - direct script fallback
    from spot_analysis import generate_pupil_samples


@dataclass
class Ray:
    """Represents a single light ray"""
    origin: np.ndarray  # Starting point [x, y, z]
    direction: np.ndarray  # Direction vector [dx, dy, dz] (normalized)
    wavelength_nm: float  # Wavelength in nm
    intensity: float  # Intensity [0, 1]
    polarization: str  # 's', 'p', or 'unpolarized'
    
    def __post_init__(self):
        """Normalize direction after initialization"""
        magnitude = np.linalg.norm(self.direction)
        if magnitude > 0:
            self.direction = self.direction / magnitude
    
    def get_point_along_ray(self, distance: float) -> np.ndarray:
        """Get point at given distance along ray"""
        return self.origin + distance * self.direction
    
    def to_dict(self) -> Dict:
        """Convert ray to dictionary"""
        return {
            'origin': self.origin.tolist(),
            'direction': self.direction.tolist(),
            'wavelength_nm': self.wavelength_nm,
            'intensity': self.intensity,
            'polarization': self.polarization
        }


class RayBundle:
    """Represents a bundle of parallel rays"""
    
    def __init__(self, 
                 origin: np.ndarray,
                 direction: np.ndarray,
                 wavelength_nm: float,
                 intensity: float,
                 polarization: str,
                 ray_count: int,
                 beam_width_mm: float = None,
                 beam_radius_mm: float = None,
                 sampling_method: str = "polar_ring"):
        """
        Initialize ray bundle
        
        Args:
            origin: Starting point of bundle
            direction: Direction of rays
            wavelength_nm: Wavelength in nm
            intensity: Intensity
            polarization: Polarization type
            ray_count: Number of rays in bundle
            beam_width_mm: Width of beam in mm
        """
        self.origin = origin
        self.direction = direction / np.linalg.norm(direction)
        self.wavelength_nm = wavelength_nm
        self.intensity = intensity
        self.polarization = polarization
        self.ray_count = max(1, int(ray_count))
        if beam_radius_mm is None:
            beam_radius_mm = (beam_width_mm or 10.0) / 2.0
        self.beam_radius_mm = float(beam_radius_mm)
        self.beam_width_mm = self.beam_radius_mm * 2.0
        self.sampling_method = sampling_method
        self.rays = self._generate_rays()
    
    def _generate_rays(self) -> List[Ray]:
        """Generate rays in bundle with specified width"""
        rays = []
        
        # Create perpendicular vectors for beam width
        # If direction is primarily along z, use x as perpendicular
        if abs(self.direction[2]) < 0.9:
            perp1 = np.array([0, 0, 1])
        else:
            perp1 = np.array([1, 0, 0])
        
        perp1 = np.cross(self.direction, perp1)
        perp1 = perp1 / np.linalg.norm(perp1)
        
        perp2 = np.cross(self.direction, perp1)
        perp2 = perp2 / np.linalg.norm(perp2)
        
        offsets = generate_pupil_samples(
            self.ray_count,
            self.beam_radius_mm,
            self.sampling_method
        )

        for x_offset, y_offset in offsets:
            ray_origin = self.origin + x_offset * perp1 + y_offset * perp2
            ray = Ray(
                origin=ray_origin.copy(),
                direction=self.direction.copy(),
                wavelength_nm=self.wavelength_nm,
                intensity=self.intensity / self.ray_count,
                polarization=self.polarization
            )
            rays.append(ray)
        
        return rays
    
    def get_rays(self) -> List[Ray]:
        """Get all rays in bundle"""
        return self.rays
    
    def transform(self, translation: np.ndarray = None, rotation_matrix: np.ndarray = None) -> 'RayBundle':
        """
        Transform bundle (translate and/or rotate)
        
        Args:
            translation: Translation vector
            rotation_matrix: Rotation matrix
        
        Returns:
            New transformed RayBundle
        """
        new_origin = self.origin.copy()
        new_direction = self.direction.copy()
        
        if translation is not None:
            new_origin = new_origin + translation
        
        if rotation_matrix is not None:
            new_direction = rotation_matrix @ new_direction
        
        new_bundle = RayBundle(
            origin=new_origin,
            direction=new_direction,
            wavelength_nm=self.wavelength_nm,
            intensity=self.intensity,
            polarization=self.polarization,
            ray_count=self.ray_count,
            beam_radius_mm=self.beam_radius_mm,
            sampling_method=self.sampling_method
        )
        
        return new_bundle


class RayTracer:
    """Ray tracing engine"""
    
    def __init__(self):
        """Initialize ray tracer"""
        self.ray_paths = []  # Store ray propagation paths
        self.intersections = []  # Store ray-surface intersections
    
    @staticmethod
    def compute_intersection_with_sphere(
        ray: Ray,
        sphere_center: np.ndarray,
        radius: float
    ) -> Optional[Tuple[float, np.ndarray]]:
        """
        Compute intersection of ray with sphere
        
        Args:
            ray: Ray object
            sphere_center: Center of sphere
            radius: Radius of sphere
        
        Returns:
            Tuple of (distance to intersection, intersection point) or None if no intersection
        """
        return _native.intersect_sphere(ray.origin, ray.direction, sphere_center, radius)
        oc = ray.origin - sphere_center
        
        a = np.dot(ray.direction, ray.direction)
        b = 2.0 * np.dot(oc, ray.direction)
        c = np.dot(oc, oc) - radius ** 2
        
        discriminant = b ** 2 - 4 * a * c
        
        if discriminant < 0:
            return None
        
        t1 = (-b - np.sqrt(discriminant)) / (2 * a)
        t2 = (-b + np.sqrt(discriminant)) / (2 * a)
        
        # Use closest positive intersection
        valid_t = [t for t in [t1, t2] if t > 1e-6]
        
        if not valid_t:
            return None
        
        t = min(valid_t)
        intersection_point = ray.get_point_along_ray(t)
        
        return (t, intersection_point)
    
    @staticmethod
    def compute_surface_normal(
        intersection_point: np.ndarray,
        surface_type: str,
        radius: float,
        sphere_center: np.ndarray
    ) -> np.ndarray:
        """
        Compute surface normal at intersection point
        
        Args:
            intersection_point: Point on surface
            surface_type: 'convex' or 'concave'
            radius: Radius of curvature
            sphere_center: Center of curvature
        
        Returns:
            Normal vector (pointing outward)
        """
        return _native.surface_normal(intersection_point, sphere_center, surface_type == 'concave')
        normal = intersection_point - sphere_center
        normal = normal / np.linalg.norm(normal)
        
        if surface_type == 'concave':
            normal = -normal
        
        return normal
    
    @staticmethod
    def refract_ray(
        ray: Ray,
        normal: np.ndarray,
        n1: float,
        n2: float
    ) -> Optional[Ray]:
        """
        Compute refracted ray using Snell's law
        
        Args:
            ray: Incident ray
            normal: Surface normal (pointing outward)
            n1: Refractive index of incident medium
            n2: Refractive index of refracted medium
        
        Returns:
            Refracted ray or None if total internal reflection
        """
        refracted_direction = _native.refract(ray.direction, normal, n1, n2)
        if refracted_direction is None:
            return None
        return Ray(ray.origin.copy(), refracted_direction, ray.wavelength_nm, ray.intensity, ray.polarization)
        normal = normal / np.linalg.norm(normal)
        cos_i = np.clip(-np.dot(normal, ray.direction), -1.0, 1.0)
        if cos_i < 0:
            normal = -normal
            cos_i = -cos_i

        n_ratio = n1 / n2
        sin_t_squared = n_ratio ** 2 * (1 - cos_i ** 2)
        
        # Check for total internal reflection
        if sin_t_squared > 1:
            return None  # Total internal reflection
        
        cos_t = np.sqrt(max(0, 1 - sin_t_squared))
        refracted_direction = n_ratio * ray.direction + (n_ratio * cos_i - cos_t) * normal
        refracted_direction = refracted_direction / np.linalg.norm(refracted_direction)
        
        return Ray(
            origin=ray.origin.copy(),
            direction=refracted_direction,
            wavelength_nm=ray.wavelength_nm,
            intensity=ray.intensity,
            polarization=ray.polarization
        )
    
    @staticmethod
    def reflect_ray(ray: Ray, normal: np.ndarray) -> Ray:
        """
        Compute reflected ray
        
        Args:
            ray: Incident ray
            normal: Surface normal
        
        Returns:
            Reflected ray
        """
        reflected_direction = _native.reflect(ray.direction, normal)
        return Ray(ray.origin.copy(), reflected_direction, ray.wavelength_nm, ray.intensity, ray.polarization)
        reflected_direction = ray.direction - 2 * np.dot(ray.direction, normal) * normal
        reflected_direction = reflected_direction / np.linalg.norm(reflected_direction)
        
        return Ray(
            origin=ray.origin.copy(),
            direction=reflected_direction,
            wavelength_nm=ray.wavelength_nm,
            intensity=ray.intensity,
            polarization=ray.polarization
        )


class RayResult:
    """Container for ray tracing results"""
    
    def __init__(self):
        """Initialize result container"""
        self.incident_rays = []
        self.refracted_rays = []
        self.reflected_rays = []
        self.intersection_points = []
        self.refraction_angles = []
        self.reflection_angles = []
        self.fresnel_coefficients = {'reflection': [], 'transmission': []}
    
    def add_result(self, incident: Ray, refracted: Optional[Ray], reflected: Optional[Ray],
                  intersection: np.ndarray, fresnel_r: float, fresnel_t: float):
        """Add ray tracing result"""
        self.incident_rays.append(incident)
        self.refracted_rays.append(refracted)
        self.reflected_rays.append(reflected)
        self.intersection_points.append(intersection)
        self.fresnel_coefficients['reflection'].append(fresnel_r)
        self.fresnel_coefficients['transmission'].append(fresnel_t)
    
    def to_dict(self) -> Dict:
        """Convert results to dictionary"""
        return {
            'incident_count': len(self.incident_rays),
            'refracted_count': len([r for r in self.refracted_rays if r is not None]),
            'reflected_count': len([r for r in self.reflected_rays if r is not None]),
            'fresnel_reflection_avg': np.mean(self.fresnel_coefficients['reflection']) if self.fresnel_coefficients['reflection'] else 0,
            'fresnel_transmission_avg': np.mean(self.fresnel_coefficients['transmission']) if self.fresnel_coefficients['transmission'] else 0
        }
