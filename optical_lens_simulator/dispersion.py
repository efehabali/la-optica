"""
Dispersion model module
Handles wavelength-dependent properties of materials
"""

import numpy as np
from typing import Dict, Tuple
try:
    from optical_lens_simulator.config import get_material_refractive_index
except ImportError:  # pragma: no cover - direct script fallback
    from config import get_material_refractive_index


class DispersionModel:
    """Wavelength dispersion calculations"""
    
    @staticmethod
    def get_dispersion_curve(material: str, wavelengths_nm: np.ndarray) -> np.ndarray:
        """
        Get refractive index for range of wavelengths
        
        Args:
            material: Material name
            wavelengths_nm: Array of wavelengths in nm
        
        Returns:
            Array of refractive indices
        """
        n_values = []
        for wavelength in wavelengths_nm:
            try:
                n = get_material_refractive_index(material, wavelength)
                n_values.append(n)
            except Exception as e:
                n_values.append(np.nan)
        
        return np.array(n_values)
    
    @staticmethod
    def chromatic_aberration(n_func, wavelengths_nm: np.ndarray, focal_length_ref: float) -> Dict:
        """
        Calculate chromatic aberration
        
        Args:
            n_func: Function that returns refractive index for wavelength
            wavelengths_nm: Array of wavelengths in nm
            focal_length_ref: Reference focal length at 589 nm
        
        Returns:
            Dictionary with aberration data
        """
        n_values = n_func(wavelengths_nm)
        n_ref = n_func(np.array([589]))[0]
        
        # Focal length changes with wavelength
        focal_lengths = focal_length_ref * n_ref / n_values
        
        # Axial chromatic aberration
        focal_shift = focal_lengths - focal_length_ref
        
        # Lateral chromatic aberration
        lateral_ca = np.abs(focal_shift) / focal_length_ref * 100  # Percentage
        
        return {
            'wavelengths': wavelengths_nm,
            'refractive_indices': n_values,
            'focal_lengths': focal_lengths,
            'axial_aberration': focal_shift,
            'lateral_aberration_percent': lateral_ca,
            'max_axial_aberration': np.max(np.abs(focal_shift)),
            'dispersion': np.max(n_values) - np.min(n_values)
        }
    
    @staticmethod
    def group_velocity_dispersion(n_func, wavelength_nm: float, dwavelength: float = 0.1) -> float:
        """
        Calculate group velocity dispersion (GVD)
        GVD ≈ -(λ/c) * d²n/dλ²
        
        Args:
            n_func: Function that returns refractive index for wavelength
            wavelength_nm: Central wavelength in nm
            dwavelength: Wavelength step for numerical differentiation
        
        Returns:
            Group velocity dispersion in ps²/mm
        """
        wavelengths = np.array([wavelength_nm - dwavelength, wavelength_nm, wavelength_nm + dwavelength])
        n_values = n_func(wavelengths)
        
        # Numerical second derivative
        d2n_dlambda2 = (n_values[2] - 2*n_values[1] + n_values[0]) / (dwavelength**2)
        
        # GVD
        c = 3e8  # m/s
        wavelength_m = wavelength_nm * 1e-9
        
        gvd = -(wavelength_m / c) * d2n_dlambda2
        gvd_ps_mm = gvd * 1e12 * 1000  # Convert to ps²/mm
        
        return gvd_ps_mm
    
    @staticmethod
    def material_dispersion(n_func, wavelengths_nm: np.ndarray, distance_mm: float) -> float:
        """
        Calculate material dispersion
        
        Args:
            n_func: Function that returns refractive index for wavelength
            wavelengths_nm: Array of wavelengths in nm
            distance_mm: Propagation distance in mm
        
        Returns:
            Dispersion time in ps
        """
        c = 3e8  # m/s
        
        n_values = n_func(wavelengths_nm)
        
        # Travel time = n * distance / c
        travel_times = n_values * (distance_mm * 1e-3) / c  # seconds
        travel_times_ps = travel_times * 1e12  # Convert to ps
        
        # Dispersion is spread
        dispersion = np.max(travel_times_ps) - np.min(travel_times_ps)
        
        return dispersion
    
    @staticmethod
    def focus_shift_wavelength(focal_length_ref: float, wavelength_ref_nm: float,
                               wavelength_nm: float, abbe_number: float) -> float:
        """
        Approximate focus shift with wavelength
        
        Args:
            focal_length_ref: Reference focal length at reference wavelength
            wavelength_ref_nm: Reference wavelength (typically 589 nm)
            wavelength_nm: Target wavelength
            abbe_number: Abbe number of material
        
        Returns:
            Focus shift in mm
        """
        if abbe_number == 0:
            return 0
        
        wavelength_ratio = wavelength_nm / wavelength_ref_nm
        
        # Approximate formula
        focus_shift = focal_length_ref * (1 - wavelength_ratio) / abbe_number
        
        return focus_shift
    
    @staticmethod
    def get_spectral_response(wavelengths_nm: np.ndarray, 
                             material_n_func, 
                             focal_length_mm: float,
                             aperture_diameter_mm: float = 25.0) -> Dict:
        """
        Compute spectral response across wavelength range
        
        Args:
            wavelengths_nm: Array of wavelengths
            material_n_func: Function to get refractive index
            focal_length_mm: Focal length at reference wavelength
            aperture_diameter_mm: Aperture diameter
        
        Returns:
            Dictionary with spectral data
        """
        n_values = material_n_func(wavelengths_nm)
        n_ref = material_n_func(np.array([589.0]))[0]
        
        # Focal length vs wavelength
        focal_lengths = focal_length_mm * n_ref / n_values
        
        # Numerical aperture varies with focal length
        na_values = aperture_diameter_mm / (2 * focal_lengths)
        
        # Diffraction-limited spot size (Airy disk)
        spot_diameters = 1.22 * wavelengths_nm / (2 * na_values)  # nm
        
        return {
            'wavelengths': wavelengths_nm,
            'refractive_indices': n_values,
            'focal_lengths': focal_lengths,
            'numerical_apertures': na_values,
            'diffraction_limited_spots': spot_diameters,
            'focal_shift_from_ref': focal_lengths - focal_length_mm,
            'focus_position_mm': focal_lengths
        }
    
    @staticmethod
    def normal_dispersion(n: float, dn_dlambda: float) -> bool:
        """
        Check if material exhibits normal dispersion
        Normal dispersion: dn/dλ < 0 (most materials in visible)
        
        Args:
            n: Refractive index
            dn_dlambda: Derivative of n with respect to wavelength
        
        Returns:
            True if normal dispersion
        """
        return dn_dlambda < 0
    
    @staticmethod
    def anomalous_dispersion(n: float, dn_dlambda: float) -> bool:
        """
        Check if material exhibits anomalous dispersion
        Anomalous dispersion: dn/dλ > 0 (near absorption lines)
        
        Args:
            n: Refractive index
            dn_dlambda: Derivative of n with respect to wavelength
        
        Returns:
            True if anomalous dispersion
        """
        return dn_dlambda > 0
