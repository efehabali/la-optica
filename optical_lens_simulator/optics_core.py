"""
Core optical calculations module
Implements fundamental optical equations: Snell's law, Fresnel equations, etc.
"""

import numpy as np
from typing import Dict, Tuple, Optional
try:
    from optical_lens_simulator.native_bridge import native as _native
except ImportError:  # Direct ``streamlit run path/to/app_streamlit.py`` mode
    from native_bridge import native as _native


class OpticsCore:
    """Core optical physics calculations"""
    
    @staticmethod
    def snells_law(n1: float, theta1_deg: float, n2: float) -> Optional[float]:
        """
        Snell's law: n1 * sin(theta1) = n2 * sin(theta2)
        
        Args:
            n1: Refractive index of first medium
            theta1_deg: Incident angle in degrees
            n2: Refractive index of second medium
        
        Returns:
            Refraction angle in degrees, or None if total internal reflection
        """
        return _native.snell_angle_deg(n1, theta1_deg, n2)
        theta1_rad = np.radians(theta1_deg)
        sin_theta1 = np.sin(theta1_rad)
        
        # Check for total internal reflection
        sin_theta2 = (n1 / n2) * sin_theta1
        
        if abs(sin_theta2) > 1.0:
            return None  # Total internal reflection
        
        theta2_rad = np.arcsin(sin_theta2)
        return np.degrees(theta2_rad)
    
    @staticmethod
    def critical_angle(n1: float, n2: float) -> float:
        """
        Calculate critical angle for total internal reflection
        theta_c = arcsin(n2/n1)
        
        Args:
            n1: Refractive index of denser medium
            n2: Refractive index of rarer medium
        
        Returns:
            Critical angle in degrees
        """
        return _native.critical_angle_deg(n1, n2)
        if n2 >= n1:
            return 0.0
        
        sin_theta_c = n2 / n1
        if sin_theta_c >= 1:
            return 90.0
        
        theta_c_rad = np.arcsin(sin_theta_c)
        return np.degrees(theta_c_rad)
    
    @staticmethod
    def fresnel_s_polarization(n1: float, n2: float, theta1_deg: float) -> Tuple[float, float]:
        """
        Fresnel equations for s-polarized light (perpendicular to plane of incidence)
        
        Args:
            n1: Refractive index of first medium
            n2: Refractive index of second medium
            theta1_deg: Incident angle in degrees
        
        Returns:
            Tuple of (reflection coefficient, transmission coefficient)
        """
        theta1_rad = np.radians(theta1_deg)
        
        # Compute refraction angle
        sin_theta1 = np.sin(theta1_rad)
        sin_theta2_sq = (n1 / n2) ** 2 * (1 - np.cos(theta1_rad) ** 2)
        
        if sin_theta2_sq > 1:
            # Total internal reflection
            return 1.0, 0.0
        
        cos_theta1 = np.cos(theta1_rad)
        cos_theta2 = np.sqrt(1 - sin_theta2_sq)
        
        # Fresnel s-polarization
        numerator_r = n1 * cos_theta1 - n2 * cos_theta2
        denominator_r = n1 * cos_theta1 + n2 * cos_theta2
        
        r_s = numerator_r / denominator_r
        R_s = r_s ** 2  # Reflectance
        T_s = 1.0 - R_s  # Transmittance (approximation)
        
        return R_s, T_s
    
    @staticmethod
    def fresnel_p_polarization(n1: float, n2: float, theta1_deg: float) -> Tuple[float, float]:
        """
        Fresnel equations for p-polarized light (parallel to plane of incidence)
        
        Args:
            n1: Refractive index of first medium
            n2: Refractive index of second medium
            theta1_deg: Incident angle in degrees
        
        Returns:
            Tuple of (reflection coefficient, transmission coefficient)
        """
        theta1_rad = np.radians(theta1_deg)
        
        # Compute refraction angle
        sin_theta1 = np.sin(theta1_rad)
        sin_theta2_sq = (n1 / n2) ** 2 * (1 - np.cos(theta1_rad) ** 2)
        
        if sin_theta2_sq > 1:
            # Total internal reflection
            return 1.0, 0.0
        
        cos_theta1 = np.cos(theta1_rad)
        cos_theta2 = np.sqrt(1 - sin_theta2_sq)
        
        # Fresnel p-polarization
        numerator_r = n2 * cos_theta1 - n1 * cos_theta2
        denominator_r = n2 * cos_theta1 + n1 * cos_theta2
        
        r_p = numerator_r / denominator_r
        R_p = r_p ** 2  # Reflectance
        T_p = 1.0 - R_p  # Transmittance (approximation)
        
        return R_p, T_p
    
    @staticmethod
    def fresnel_unpolarized(n1: float, n2: float, theta1_deg: float) -> Tuple[float, float]:
        """
        Fresnel equations for unpolarized light (average of s and p)
        
        Args:
            n1: Refractive index of first medium
            n2: Refractive index of second medium
            theta1_deg: Incident angle in degrees
        
        Returns:
            Tuple of (reflection coefficient, transmission coefficient)
        """
        R_s, T_s = OpticsCore.fresnel_s_polarization(n1, n2, theta1_deg)
        R_p, T_p = OpticsCore.fresnel_p_polarization(n1, n2, theta1_deg)
        
        R_unpol = (R_s + R_p) / 2
        T_unpol = (T_s + T_p) / 2
        
        return R_unpol, T_unpol
    
    @staticmethod
    def fresnel_coefficients(n1: float, n2: float, theta1_deg: float, 
                            polarization: str = 'unpolarized') -> Dict[str, float]:
        """
        Get Fresnel coefficients for given configuration
        
        Args:
            n1: Refractive index of first medium
            n2: Refractive index of second medium
            theta1_deg: Incident angle in degrees
            polarization: 's_polarized', 'p_polarized', or 'unpolarized'
        
        Returns:
            Dictionary with reflection and transmission coefficients
        """
        return _native.fresnel(n1, n2, theta1_deg, polarization)
        if polarization == 's_polarized':
            R, T = OpticsCore.fresnel_s_polarization(n1, n2, theta1_deg)
        elif polarization == 'p_polarized':
            R, T = OpticsCore.fresnel_p_polarization(n1, n2, theta1_deg)
        else:  # unpolarized
            R, T = OpticsCore.fresnel_unpolarized(n1, n2, theta1_deg)
        
        return {
            'reflection': R,
            'transmission': T,
            'reflectance': R,
            'transmittance': T,
            'absorptance': max(0, 1 - R - T)
        }
    
    @staticmethod
    def lensmaker_equation(n_lens: float, n_medium: float, R1: float, R2: float,
                          thickness: float = 0) -> float:
        """
        Lensmaker equation for lens focal length
        For thick lens: 1/f = (n-1) * [1/R1 - 1/R2 + (n-1)*d/(n*R1*R2)]
        
        Args:
            n_lens: Refractive index of lens
            n_medium: Refractive index of surrounding medium
            R1: Radius of curvature of first surface (positive if convex)
            R2: Radius of curvature of second surface (positive if convex)
            thickness: Lens thickness in mm
        
        Returns:
            Focal length in mm
        """
        return _native.lensmaker(n_lens, n_medium, R1, R2, thickness)
        n_relative = n_lens / n_medium
        
        # Handle infinite radii
        if R1 == float('inf') and R2 == float('inf'):
            return float('inf')
        
        if R1 == float('inf'):
            term1_2 = -1 / R2
        elif R2 == float('inf'):
            term1_2 = 1 / R1
        else:
            term1_2 = 1 / R1 - 1 / R2
        
        # For thin lens (thickness ~ 0)
        if thickness == 0 or R1 == float('inf') or R2 == float('inf'):
            power = (n_relative - 1) * term1_2
        else:
            # Thick lens term
            thick_term = (n_relative - 1) * thickness / (n_relative * R1 * R2)
            power = (n_relative - 1) * term1_2 + thick_term
        
        if power == 0:
            return float('inf')
        
        focal_length = 1 / power
        return focal_length
    
    @staticmethod
    def beam_convergence_point(focal_length: float, object_distance: float) -> float:
        """
        Thin lens equation: 1/f = 1/do + 1/di
        
        Args:
            focal_length: Focal length in mm
            object_distance: Object distance in mm
        
        Returns:
            Image distance in mm
        """
        if focal_length == 0:
            return float('inf')
        
        if object_distance == 0:
            return float('inf')
        
        # 1/di = 1/f - 1/do
        power_di = 1 / focal_length - 1 / object_distance
        
        if abs(power_di) < 1e-10:
            return float('inf')
        
        return 1 / power_di
    
    @staticmethod
    def magnification(object_distance: float, image_distance: float) -> float:
        """
        Magnification from thin lens equation
        m = -di / do
        
        Args:
            object_distance: Object distance in mm
            image_distance: Image distance in mm
        
        Returns:
            Magnification factor
        """
        if object_distance == 0:
            return float('inf')
        
        return -image_distance / object_distance
    
    @staticmethod
    def numerical_aperture(n_medium: float, half_angle_deg: float) -> float:
        """
        Numerical aperture
        NA = n * sin(θ)
        
        Args:
            n_medium: Refractive index of medium
            half_angle_deg: Half angle of cone in degrees
        
        Returns:
            Numerical aperture
        """
        half_angle_rad = np.radians(half_angle_deg)
        return n_medium * np.sin(half_angle_rad)
    
    @staticmethod
    def rayleigh_criterion(wavelength_nm: float, numerical_aperture: float) -> float:
        """
        Rayleigh criterion for diffraction limit
        δ = 0.61 * λ / NA
        
        Args:
            wavelength_nm: Wavelength in nm
            numerical_aperture: Numerical aperture
        
        Returns:
            Minimum resolvable distance in nm
        """
        if numerical_aperture == 0:
            return float('inf')
        
        wavelength_um = wavelength_nm / 1000
        return 0.61 * wavelength_um * 1000 / numerical_aperture  # Result in nm
    
    @staticmethod
    def abbe_number(n_F: float, n_d: float, n_C: float) -> float:
        """
        Abbe number (V-number) for chromatic dispersion
        V = (n_d - 1) / (n_F - n_C)
        
        Args:
            n_F: Refractive index at F-line (486 nm)
            n_d: Refractive index at d-line (589 nm)
            n_C: Refractive index at C-line (656 nm)
        
        Returns:
            Abbe number
        """
        denominator = n_F - n_C
        if abs(denominator) < 1e-10:
            return float('inf')
        
        return (n_d - 1) / denominator
