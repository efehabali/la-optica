"""
Interference module
General interference calculations and effects
"""

import numpy as np
from scipy import special as _special
from typing import Dict, Tuple, List


class InterferenceModel:
    """Interference calculations"""
    
    @staticmethod
    def double_slit_pattern(wavelength_nm: float, slit_separation_um: float,
                           slit_width_um: float, screen_distance_mm: float,
                           position_range_mm: Tuple[float, float] = (-5, 5)) -> Dict:
        """
        Calculate intensity pattern for double slit experiment
        
        Args:
            wavelength_nm: Wavelength in nm
            slit_separation_um: Separation between slits in micrometers
            slit_width_um: Width of each slit
            screen_distance_mm: Distance to screen
            position_range_mm: Position range on screen
        
        Returns:
            Dictionary with pattern data
        """
        wavelength_m = wavelength_nm * 1e-9
        slit_sep_m = slit_separation_um * 1e-6
        slit_width_m = slit_width_um * 1e-6
        screen_dist_m = screen_distance_mm * 1e-3
        
        # Position on screen
        positions = np.linspace(position_range_mm[0], position_range_mm[1], 200)
        positions_m = positions * 1e-3
        
        # Path difference
        path_diff = slit_sep_m * positions_m / screen_dist_m
        
        # Phase difference
        phase_diff = 2 * np.pi * path_diff / wavelength_m
        
        # Intensity from double slit
        # I = 4*cos²(δ/2) for equal amplitude slits
        intensity_interference = np.cos(phase_diff / 2) ** 2
        
        # Diffraction envelope from single slit
        # I_env = sinc²(π*a*sin(θ)/λ)
        angle = np.arctan(positions_m / screen_dist_m)
        diff_parameter = np.pi * slit_width_m * np.sin(angle) / wavelength_m
        
        # Avoid division by zero
        diff_parameter = np.where(np.abs(diff_parameter) < 1e-10, 1e-10, diff_parameter)
        intensity_diffraction = (np.sin(diff_parameter) / diff_parameter) ** 2
        
        # Total intensity
        intensity_total = intensity_interference * intensity_diffraction * 4  # Normalized
        
        return {
            'positions_mm': positions,
            'intensity_interference': intensity_interference,
            'intensity_diffraction': intensity_diffraction,
            'intensity_total': intensity_total,
            'wavelength_nm': wavelength_nm,
            'fringe_spacing_mm': wavelength_m * screen_dist_m / slit_sep_m * 1e3,
            'visibility': np.max(intensity_total) / (np.max(intensity_total) + 1e-10)
        }
    
    @staticmethod
    def single_slit_diffraction(wavelength_nm: float, slit_width_um: float,
                               screen_distance_mm: float,
                               angle_range_deg: Tuple[float, float] = (-10, 10)) -> Dict:
        """
        Calculate single slit diffraction pattern
        
        Args:
            wavelength_nm: Wavelength in nm
            slit_width_um: Slit width in micrometers
            screen_distance_mm: Distance to screen
            angle_range_deg: Angle range in degrees
        
        Returns:
            Dictionary with diffraction pattern
        """
        wavelength_m = wavelength_nm * 1e-9
        slit_width_m = slit_width_um * 1e-6
        
        # Angles
        angles_deg = np.linspace(angle_range_deg[0], angle_range_deg[1], 200)
        angles_rad = np.radians(angles_deg)
        
        # Diffraction parameter
        b = np.pi * slit_width_m * np.sin(angles_rad) / wavelength_m
        
        # Avoid division by zero
        b = np.where(np.abs(b) < 1e-10, 1e-10, b)
        
        # Intensity
        intensity = (np.sin(b) / b) ** 2
        intensity = intensity / np.max(intensity)  # Normalize
        
        # Minima occur at b = m*π, m = ±1, ±2, ...
        minima_angles = []
        for m in [-3, -2, -1, 1, 2, 3]:
            angle_min = np.degrees(np.arcsin(m * wavelength_m / slit_width_m))
            if angle_range_deg[0] <= angle_min <= angle_range_deg[1]:
                minima_angles.append(angle_min)
        
        return {
            'angles_deg': angles_deg,
            'intensity': intensity,
            'wavelength_nm': wavelength_nm,
            'slit_width_um': slit_width_um,
            'minima_angles': minima_angles,
            'main_lobe_width_deg': 2 * np.degrees(np.arcsin(wavelength_m / slit_width_m))
        }
    
    @staticmethod
    def circular_aperture_airy_disk(wavelength_nm: float, aperture_diameter_um: float,
                                   screen_distance_mm: float,
                                   radial_range_um: Tuple[float, float] = (0, 500)) -> Dict:
        """
        Calculate Airy disk pattern for circular aperture
        
        Args:
            wavelength_nm: Wavelength in nm
            aperture_diameter_um: Aperture diameter in micrometers
            screen_distance_mm: Distance to screen
            radial_range_um: Radial range on screen in micrometers
        
        Returns:
            Dictionary with Airy pattern
        """
        wavelength_m = wavelength_nm * 1e-9
        aperture_d_m = aperture_diameter_um * 1e-6
        screen_dist_m = screen_distance_mm * 1e-3
        
        # Radial positions
        radii_um = np.linspace(radial_range_um[0], radial_range_um[1], 300)
        radii_m = radii_um * 1e-6
        
        # Angles
        angles = np.arctan(radii_m / screen_dist_m)
        
        # Airy disk parameter
        v = np.pi * aperture_d_m * np.sin(angles) / wavelength_m
        
        # Avoid division by zero
        v = np.where(np.abs(v) < 1e-10, 1e-10, v)
        
        # Airy disk intensity
        intensity = (2 * scipy_j1(v) / v) ** 2
        intensity = intensity / np.max(intensity)
        
        # First dark ring (first zero of J1)
        first_zero_j1 = 3.8317  # First zero of Bessel function J1
        first_dark_radius = first_zero_j1 * wavelength_m * screen_dist_m / (np.pi * aperture_d_m)
        first_dark_radius_um = first_dark_radius * 1e6
        
        # Rayleigh criterion
        rayleigh_limit = 1.22 * wavelength_m * screen_dist_m / aperture_d_m
        rayleigh_limit_um = rayleigh_limit * 1e6
        
        return {
            'radii_um': radii_um,
            'intensity': intensity,
            'wavelength_nm': wavelength_nm,
            'aperture_diameter_um': aperture_diameter_um,
            'first_dark_ring_um': first_dark_radius_um,
            'rayleigh_limit_um': rayleigh_limit_um,
            'intensity_first_ring': intensity[np.argmin(np.abs(radii_um - first_dark_radius_um))]
        }
    
    @staticmethod
    def two_beam_interference(amplitude1: float, amplitude2: float,
                            phase_diff_rad: float) -> float:
        """
        Calculate intensity from two-beam interference
        I = |E1 + E2|² = E1² + E2² + 2*E1*E2*cos(Δφ)
        
        Args:
            amplitude1: Amplitude of first wave
            amplitude2: Amplitude of second wave
            phase_diff_rad: Phase difference in radians
        
        Returns:
            Resulting intensity
        """
        I1 = amplitude1 ** 2
        I2 = amplitude2 ** 2
        I_cross = 2 * amplitude1 * amplitude2 * np.cos(phase_diff_rad)
        
        I_total = I1 + I2 + I_cross
        
        return max(0, I_total)  # Intensity cannot be negative
    
    @staticmethod
    def visibility(I_max: float, I_min: float) -> float:
        """
        Calculate fringe visibility
        V = (I_max - I_min) / (I_max + I_min)
        
        Args:
            I_max: Maximum intensity
            I_min: Minimum intensity
        
        Returns:
            Visibility (0 to 1)
        """
        if I_max + I_min == 0:
            return 0
        
        V = (I_max - I_min) / (I_max + I_min)
        return np.clip(V, 0, 1)
    
    @staticmethod
    def contrast(I_max: float, I_min: float) -> float:
        """
        Calculate fringe contrast (alternative to visibility)
        C = (I_max - I_min) / I_max
        
        Args:
            I_max: Maximum intensity
            I_min: Minimum intensity
        
        Returns:
            Contrast (0 to 1)
        """
        if I_max == 0:
            return 0
        
        C = (I_max - I_min) / I_max
        return np.clip(C, 0, 1)
    
    @staticmethod
    def coherence_length(wavelength_nm: float, spectral_width_nm: float) -> float:
        """
        Calculate coherence length for partially coherent light
        L_c = λ²/Δλ
        
        Args:
            wavelength_nm: Central wavelength in nm
            spectral_width_nm: Spectral width in nm
        
        Returns:
            Coherence length in micrometers
        """
        if spectral_width_nm == 0:
            return float('inf')
        
        L_c = wavelength_nm ** 2 / spectral_width_nm
        return L_c / 1000  # Convert to micrometers
    
    @staticmethod
    def coherence_time(wavelength_nm: float, spectral_width_nm: float) -> float:
        """
        Calculate coherence time for partially coherent light
        τ_c = λ²/(c*Δλ)
        
        Args:
            wavelength_nm: Central wavelength in nm
            spectral_width_nm: Spectral width in nm
        
        Returns:
            Coherence time in femtoseconds
        """
        if spectral_width_nm == 0:
            return float('inf')
        
        c = 3e8  # m/s
        wavelength_m = wavelength_nm * 1e-9
        spectral_width_m = spectral_width_nm * 1e-9
        
        tau_c = wavelength_m ** 2 / (c * spectral_width_m)
        return tau_c * 1e15  # Convert to femtoseconds


def scipy_j1(x: np.ndarray) -> np.ndarray:
    """Bessel function of the first kind, order 1 (exact, ``scipy.special.j1``).

    The name is kept for existing callers. It was previously a piecewise
    approximation that was wrong by up to 1.16 for 1 < x < 3.
    """
    return _special.j1(np.asarray(x, dtype=float))
