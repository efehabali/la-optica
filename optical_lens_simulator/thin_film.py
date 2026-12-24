"""
Thin film interference module
Calculations for coated optics and interference effects
"""

import json
import numpy as np
from typing import Dict, Tuple, List
try:
    from optical_lens_simulator.config import COATINGS
except ImportError:  # pragma: no cover - direct script fallback
    from config import COATINGS


class ThinFilmCoating:
    """Thin film interference calculations"""

    @staticmethod
    def _complex_refractive_index(value) -> complex:
        """Parse real or complex refractive-index values from UI/JSON input."""
        if isinstance(value, complex):
            return value
        if isinstance(value, (int, float, np.number)):
            return complex(float(value), 0.0)
        if isinstance(value, str):
            cleaned = value.strip().replace("i", "j")
            return complex(cleaned)
        raise ValueError(f"Invalid refractive index value: {value!r}")

    @staticmethod
    def _layer_from_mapping(layer: Dict) -> Tuple[complex, float]:
        n = layer.get('n', layer.get('refractive_index', layer.get('index')))
        thickness = layer.get('thickness_nm', layer.get('thickness'))
        if n is None or thickness is None:
            raise ValueError("Each layer must define n/refractive_index and thickness_nm")
        thickness = float(thickness)
        if thickness < 0:
            raise ValueError("Layer thickness must be non-negative")
        return ThinFilmCoating._complex_refractive_index(n), thickness

    @staticmethod
    def _cos_theta_in_layer(n_incident: complex, sin_theta_incident: complex,
                            n_layer: complex) -> complex:
        sin_theta_layer = n_incident * sin_theta_incident / n_layer
        cos_theta = np.sqrt(1.0 - sin_theta_layer * sin_theta_layer + 0j)
        if np.real(n_layer * cos_theta) < 0:
            cos_theta = -cos_theta
        return cos_theta

    @staticmethod
    def _admittance(n: complex, cos_theta: complex, polarization: str) -> complex:
        if polarization == 'p_polarized':
            return cos_theta / n
        return n * cos_theta

    @staticmethod
    def transfer_matrix_stack(n_incident: float, n_substrate: float, layers: List[Dict],
                              wavelength_nm: float, incident_angle_deg: float = 0,
                              polarization: str = 'unpolarized') -> Dict:
        """
        Calculate thin-film stack response using the characteristic matrix method.

        Layer entries accept {"n": 1.38, "thickness_nm": 100}. Complex indices
        may be supplied as Python complex values or strings such as "0.2+3.0j".
        Returned R/T/A values are power fractions.
        """
        if wavelength_nm <= 0:
            raise ValueError("wavelength_nm must be positive")

        parsed_layers = [ThinFilmCoating._layer_from_mapping(layer) for layer in layers]
        n0 = ThinFilmCoating._complex_refractive_index(n_incident)
        ns = ThinFilmCoating._complex_refractive_index(n_substrate)
        theta0 = np.radians(float(incident_angle_deg))
        sin0 = complex(np.sin(theta0), 0.0)

        def solve(pol: str) -> Dict[str, float]:
            cos0 = ThinFilmCoating._cos_theta_in_layer(n0, sin0, n0)
            coss = ThinFilmCoating._cos_theta_in_layer(n0, sin0, ns)
            q0 = ThinFilmCoating._admittance(n0, cos0, pol)
            qs = ThinFilmCoating._admittance(ns, coss, pol)
            matrix = np.identity(2, dtype=complex)

            for n_layer, thickness_nm in parsed_layers:
                cos_layer = ThinFilmCoating._cos_theta_in_layer(n0, sin0, n_layer)
                q_layer = ThinFilmCoating._admittance(n_layer, cos_layer, pol)
                delta = 2.0 * np.pi * n_layer * thickness_nm * cos_layer / wavelength_nm
                layer_matrix = np.array([
                    [np.cos(delta), 1j * np.sin(delta) / q_layer],
                    [1j * q_layer * np.sin(delta), np.cos(delta)]
                ], dtype=complex)
                matrix = matrix @ layer_matrix

            b = matrix[0, 0] + matrix[0, 1] * qs
            c = matrix[1, 0] + matrix[1, 1] * qs
            denominator = q0 * b + c
            if abs(denominator) < 1e-18:
                raise ZeroDivisionError("Thin-film transfer matrix denominator is near zero")

            r_amp = (q0 * b - c) / denominator
            t_amp = 2.0 * q0 / denominator
            reflectance = float(np.abs(r_amp) ** 2)
            transmittance = float(np.real(qs / q0) * (np.abs(t_amp) ** 2))
            reflectance = float(np.clip(reflectance, 0.0, 1.0))
            transmittance = float(np.clip(transmittance, 0.0, max(0.0, 1.0 - reflectance)))
            absorption = max(0.0, 1.0 - reflectance - transmittance)
            return {
                'reflectance': reflectance,
                'transmittance': transmittance,
                'absorption_loss': absorption,
                'r_amplitude': r_amp,
                't_amplitude': t_amp
            }

        if polarization == 's_polarized':
            result = solve('s_polarized')
        elif polarization == 'p_polarized':
            result = solve('p_polarized')
        else:
            s_result = solve('s_polarized')
            p_result = solve('p_polarized')
            result = {
                'reflectance': 0.5 * (s_result['reflectance'] + p_result['reflectance']),
                'transmittance': 0.5 * (s_result['transmittance'] + p_result['transmittance']),
                'absorption_loss': 0.5 * (s_result['absorption_loss'] + p_result['absorption_loss']),
                's_polarized': s_result,
                'p_polarized': p_result
            }
        result.update({
            'n_incident': n_incident,
            'n_substrate': n_substrate,
            'layers': [{'n': n, 'thickness_nm': d} for n, d in parsed_layers],
            'wavelength_nm': float(wavelength_nm),
            'incident_angle_deg': float(incident_angle_deg),
            'polarization': polarization,
            'method': 'characteristic_matrix'
        })
        return result
    
    @staticmethod
    def fresnel_reflection_coated(n_air: float, n_film: float, n_substrate: float,
                                 thickness_nm: float, wavelength_nm: float,
                                 incident_angle_deg: float = 0) -> float:
        """
        Calculate reflection coefficient for thin film coating
        Using transfer matrix method for normal incidence
        
        Args:
            n_air: Refractive index of incident medium
            n_film: Refractive index of film
            n_substrate: Refractive index of substrate
            thickness_nm: Film thickness in nm
            wavelength_nm: Wavelength in nm
            incident_angle_deg: Incident angle in degrees
        
        Returns:
            Reflection coefficient
        """
        result = ThinFilmCoating.transfer_matrix_stack(
            n_air,
            n_substrate,
            [{'n': n_film, 'thickness_nm': thickness_nm}],
            wavelength_nm,
            incident_angle_deg,
            polarization='unpolarized'
        )
        return result['reflectance']

    @staticmethod
    def coating_model(coating_key: str, wavelength_nm: float, incident_angle_deg: float = 0,
                      polarization: str = 'unpolarized', intensity: float = 1.0,
                      uv_level: float = 0.0, parameters: Dict = None,
                      n_substrate: float = None, n_medium: float = 1.0) -> Dict:
        """
        Approximate coating response model.

        The goal is visual and educational plausibility, not catalog-grade coating
        design. Returned reflectance/transmittance are intensity fractions.

        The 'uncoated' surface is computed exactly from the Fresnel equations for
        ``n_medium`` -> ``n_substrate`` (default 1.0 -> 1.52, the module's generic
        crown-glass value). The other coating models remain approximate.
        """
        key = coating_key if coating_key in COATINGS else 'uncoated'
        data = COATINGS[key]
        parameters = parameters or {}
        wl = float(wavelength_nm)
        angle_penalty = min(0.10, abs(incident_angle_deg) / 900.0)
        metadata = {
            'category': data.get('category', 'basic'),
            'description': data.get('description', ''),
            'surface_effect': data.get('category') == 'surface'
        }

        def clamp_rt(r, t):
            r = float(np.clip(r, 0.0, 1.0))
            t = float(np.clip(t, 0.0, 1.0 - r))
            return r, t, max(0.0, 1.0 - r - t)

        def gaussian(center, width, floor=0.0, peak=1.0):
            width = max(width, 1e-6)
            return floor + (peak - floor) * np.exp(-0.5 * ((wl - center) / width) ** 2)

        category = data.get('category', 'basic')

        if key == 'uncoated':
            bare = ThinFilmCoating.transfer_matrix_stack(
                n_medium, 1.52 if n_substrate is None else n_substrate, [], wl,
                incident_angle_deg, polarization
            )
            r, t = bare['reflectance'], bare['transmittance']

        elif category == 'ar':
            if key == 'single_layer_ar':
                design = data.get('design_wavelength_nm', 550)
                r = 0.006 + 0.045 * (1.0 - gaussian(design, 120))
            elif key == 'broadband_ar':
                r = 0.006 if 420 <= wl <= 700 else 0.025
            elif key == 'v_coating_laser_ar':
                design = data.get('design_wavelength_nm', 532)
                r = 0.0015 + 0.10 * (1.0 - gaussian(design, 25))
            else:
                band = data.get('band_nm', (420, 700))
                r = 0.007 if band[0] <= wl <= band[1] else 0.055
            r += angle_penalty * 0.4
            t = 0.995 - r

        elif category == 'mirror':
            metal = data.get('metal')
            if key == 'high_reflector_dielectric':
                r = 0.985 if 450 <= wl <= 700 else 0.92
            elif metal == 'gold':
                r = 0.74 if wl < 550 else min(0.98, 0.86 + (wl - 550) / 3500.0)
            elif metal == 'silver':
                r = 0.94 if 420 <= wl <= 1100 else 0.86
            else:
                r = 0.88 if wl < 300 else (0.91 if wl < 750 else 0.86)
            if data.get('protected'):
                r -= 0.015
            if data.get('enhanced') and 430 <= wl <= 700:
                r += 0.035
            if data.get('uv_enhanced') and wl <= 400:
                r += 0.06
            t = 0.0

        elif category == 'beamsplitter':
            r, t = data.get('ratio', (0.5, 0.5))

        elif key == 'polarizing_beamsplitter':
            if polarization == 's_polarized':
                r, t = 0.95, 0.03
            elif polarization == 'p_polarized':
                r, t = 0.04, 0.93
            else:
                r, t = 0.50, 0.48

        elif category in ('filter', 'eyewear'):
            r = 0.04
            if key == 'dichroic_filter':
                cut = parameters.get('cutoff_wavelength_nm', data.get('cut_nm', 560))
                t = 0.88 if wl < cut else 0.08
                r = 0.08 if t > 0.5 else 0.86
            elif key == 'bandpass_filter':
                center = parameters.get('center_wavelength_nm', data.get('center_nm', 550))
                bandwidth = parameters.get('bandwidth_nm', data.get('bandwidth_nm', 80))
                t = 0.88 * gaussian(center, bandwidth / 2.35)
                r = 0.06 + 0.70 * (1.0 - t / 0.88)
            elif key == 'longpass_filter':
                cut = parameters.get('cutoff_wavelength_nm', data.get('cut_on_nm', 550))
                t = 0.90 if wl >= cut else 0.04
                r = 0.06 if t > 0.5 else 0.82
            elif key == 'shortpass_filter':
                cut = parameters.get('cutoff_wavelength_nm', data.get('cut_off_nm', 550))
                t = 0.90 if wl <= cut else 0.04
                r = 0.06 if t > 0.5 else 0.82
            elif key == 'notch_filter':
                center = parameters.get('center_wavelength_nm', data.get('center_nm', 532))
                bandwidth = parameters.get('bandwidth_nm', data.get('bandwidth_nm', 35))
                reject = gaussian(center, bandwidth / 2.35)
                t = 0.90 * (1.0 - 0.92 * reject)
                r = 0.05 + 0.75 * reject
            elif key == 'neutral_density_filter':
                t = 10 ** (-parameters.get('optical_density', data.get('optical_density', 0.6)))
                r = 0.04
            elif key == 'hot_mirror_ir_reflecting':
                t = 0.90 if wl < data.get('cut_nm', 700) else 0.12
                r = 0.05 if wl < data.get('cut_nm', 700) else 0.82
            elif key == 'cold_mirror_visible_reflecting':
                t = 0.12 if wl < data.get('cut_nm', 700) else 0.86
                r = 0.82 if wl < data.get('cut_nm', 700) else 0.06
            elif key in ('uv_blocking', 'uv400_eyewear'):
                t = 0.01 if wl < data.get('cut_nm', 400) else 0.92
                r = 0.10 if wl < data.get('cut_nm', 400) else 0.04
            elif key == 'ir_blocking':
                t = 0.90 if wl < data.get('cut_nm', 700) else 0.04
                r = 0.05 if wl < data.get('cut_nm', 700) else 0.75
            elif key == 'blue_light_blocking':
                t = 0.55 if 400 <= wl <= 470 else 0.92
                r = 0.05
            else:
                t = 0.90

        elif category == 'surface':
            surface_losses = {
                'scratch_resistant_hard_coat': 0.015,
                'hydrophobic': 0.006,
                'oleophobic': 0.008,
                'anti_fog': 0.020
            }
            loss = surface_losses.get(key, 0.01)
            r, t = 0.04 + loss * 0.35, 0.96 - loss

        elif key == 'photochromic':
            darkening = np.clip(0.15 + 0.75 * max(uv_level, 0.0) + 0.25 * intensity, 0.0, 0.85)
            metadata['darkening_factor'] = float(darkening)
            r, t = 0.06, 0.90 * (1.0 - darkening)

        elif key in ('polarizing_coating',):
            if polarization == 's_polarized':
                r, t = 0.08, 0.84
            elif polarization == 'p_polarized':
                r, t = 0.10, 0.30
            else:
                r, t = 0.09, 0.57

        elif category == 'custom':
            if key == 'custom_thin_film':
                n_film = float(parameters.get('coating_refractive_index', 1.38))
                thickness_nm = float(parameters.get('coating_thickness_nm', 100.0))
                layer_count = max(1, int(parameters.get('layer_count', 1)))
                layers = [{'n': n_film, 'thickness_nm': thickness_nm} for _ in range(layer_count)]
                stack = ThinFilmCoating.transfer_matrix_stack(
                    1.0, 1.52, layers, wl, incident_angle_deg, polarization
                )
                r = stack['reflectance']
                t = stack['transmittance']
                metadata.update({
                    'method': stack['method'],
                    'layer_count': layer_count,
                    'layers': [{'n': n_film, 'thickness_nm': thickness_nm} for _ in range(layer_count)]
                })
            else:
                try:
                    layers = json.loads(parameters.get('layers_json', '[]'))
                    if not isinstance(layers, list):
                        raise ValueError("layers_json must decode to a list")
                    stack = ThinFilmCoating.transfer_matrix_stack(
                        1.0, 1.52, layers, wl, incident_angle_deg, polarization
                    )
                    r = stack['reflectance']
                    t = stack['transmittance']
                    metadata.update({
                        'method': stack['method'],
                        'layer_count': len(layers),
                        'layers': layers
                    })
                except Exception as exc:
                    layer_count = 0
                    r = min(0.80, 0.10 + 0.045)
                    t = 0.94 - r
                    metadata.update({
                        'method': 'fallback_invalid_multilayer_stack',
                        'layer_count': layer_count,
                        'warning': str(exc)
                    })

        else:
            r, t = 0.04, 0.94

        r, t, a = clamp_rt(r, t)
        return {
            'coating_key': key,
            'coating_name': data.get('name', key),
            'reflectance': r,
            'transmittance': t,
            'absorption_loss': a,
            'reflection_factor': r,
            'transmission_factor': t,
            'metadata': metadata
        }
    
    @staticmethod
    def anti_reflective_coating_single_layer(n_substrate: float, wavelength_nm: float,
                                            incident_index: float = 1.0) -> Dict:
        """
        Design single-layer anti-reflective coating
        Optimal thickness: λ/(4*n_film)
        Optimal index: sqrt(n_air * n_substrate)
        
        Args:
            n_substrate: Refractive index of substrate
            wavelength_nm: Design wavelength in nm
            incident_index: Refractive index of incident medium
        
        Returns:
            Dictionary with coating parameters
        """
        # Optimal coating index
        n_optimal = np.sqrt(incident_index * n_substrate)
        
        # Optimal thickness (quarter-wave at design wavelength)
        thickness_optimal = wavelength_nm / (4 * n_optimal)
        
        # Reflection at design wavelength
        R_design = ThinFilmCoating.fresnel_reflection_coated(
            incident_index, n_optimal, n_substrate, thickness_optimal, wavelength_nm
        )
        
        # Reflection at other wavelengths
        wavelengths = np.linspace(400, 700, 31)
        reflections = []
        for wavelength in wavelengths:
            R = ThinFilmCoating.fresnel_reflection_coated(
                incident_index, n_optimal, n_substrate, thickness_optimal, wavelength
            )
            reflections.append(R)
        
        return {
            'optimal_index': n_optimal,
            'optimal_thickness_nm': thickness_optimal,
            'reflection_at_design': R_design,
            'wavelength_range': wavelengths,
            'reflection_range': reflections,
            'average_reflection': np.mean(reflections)
        }
    
    @staticmethod
    def mirror_coating_metals(wavelength_nm: float, metal_type: str = 'aluminum') -> Dict:
        """
        Get parameters for metallic mirror coatings
        
        Args:
            wavelength_nm: Wavelength in nm
            metal_type: Type of metal ('aluminum', 'silver', 'gold')
        
        Returns:
            Dictionary with mirror properties
        """
        # Approximate refractive indices for metals (complex)
        # Values are approximate for visible wavelengths
        metal_data = {
            'aluminum': {
                'n': 0.5 + 5.0j,  # Approximate complex index
                'reflectance': 0.95,
                'description': 'Broadband mirror, good in UV-IR'
            },
            'silver': {
                'n': 0.13 + 3.97j,
                'reflectance': 0.97,
                'description': 'Highest reflectance in visible-IR'
            },
            'gold': {
                'n': 0.47 + 2.08j,
                'reflectance': 0.96,
                'description': 'Good reflectance, appears golden'
            }
        }
        
        if metal_type not in metal_data:
            metal_type = 'aluminum'
        
        data = metal_data[metal_type]
        
        return {
            'metal': metal_type,
            'complex_index': str(data['n']),
            'reflectance': data['reflectance'],
            'transmittance': 0,
            'absorptance': 1 - data['reflectance'],
            'description': data['description']
        }
    
    @staticmethod
    def bragg_mirror(n1: float, n2: float, wavelength_nm: float, 
                    num_periods: int = 4) -> Dict:
        """
        Design Bragg mirror (multilayer dielectric mirror)
        
        Args:
            n1: Refractive index of first material
            n2: Refractive index of second material
            wavelength_nm: Design wavelength in nm
            num_periods: Number of layer pairs
        
        Returns:
            Dictionary with Bragg mirror design
        """
        # Optimal layer thickness: λ/(4*n)
        thickness1 = wavelength_nm / (4 * n1)
        thickness2 = wavelength_nm / (4 * n2)
        
        total_thickness = num_periods * (thickness1 + thickness2)
        
        # Reflection coefficient improves with number of periods
        # Approximation: R ≈ [(n2/n1 - 1)/(n2/n1 + 1)]^(2*N)
        
        intensity_ratio = n2 / n1
        refl_per_interface = (intensity_ratio - 1) / (intensity_ratio + 1)
        R_bragg = refl_per_interface ** (2 * num_periods)
        
        return {
            'material1': {'index': n1, 'thickness_nm': thickness1},
            'material2': {'index': n2, 'thickness_nm': thickness2},
            'num_periods': num_periods,
            'total_thickness_nm': total_thickness,
            'reflectance_at_design': R_bragg,
            'reflectance_bandwidth': 'Increases with number of periods',
            'design_wavelength': wavelength_nm
        }
    
    @staticmethod
    def optical_path_difference(n1: float, thickness1: float, 
                               n2: float, thickness2: float) -> float:
        """
        Calculate optical path difference for two layers
        OPD = n1*t1 - n2*t2
        
        Args:
            n1: Index of first material
            thickness1: Thickness of first layer
            n2: Index of second material
            thickness2: Thickness of second layer
        
        Returns:
            Optical path difference
        """
        opd = n1 * thickness1 - n2 * thickness2
        return opd
    
    @staticmethod
    def phase_shift_from_opd(opd: float, wavelength_nm: float) -> float:
        """
        Calculate phase shift from optical path difference
        Phase shift = 2π * OPD / λ
        
        Args:
            opd: Optical path difference
            wavelength_nm: Wavelength in nm
        
        Returns:
            Phase shift in radians
        """
        phase = 2 * np.pi * opd / wavelength_nm
        return phase
    
    @staticmethod
    def is_constructive_interference(opd: float, wavelength_nm: float,
                                    tolerance: float = 0.1) -> bool:
        """
        Check if optical path difference leads to constructive interference
        Constructive: OPD = m*λ, m = integer
        
        Args:
            opd: Optical path difference in nm
            wavelength_nm: Wavelength in nm
            tolerance: Tolerance for matching
        
        Returns:
            True if approximately constructive interference
        """
        ratio = opd / wavelength_nm
        nearest_integer = round(ratio)
        error = abs(ratio - nearest_integer)
        
        return error < tolerance
    
    @staticmethod
    def is_destructive_interference(opd: float, wavelength_nm: float,
                                   tolerance: float = 0.1) -> bool:
        """
        Check if optical path difference leads to destructive interference
        Destructive: OPD = (m + 0.5)*λ, m = integer
        
        Args:
            opd: Optical path difference in nm
            wavelength_nm: Wavelength in nm
            tolerance: Tolerance for matching
        
        Returns:
            True if approximately destructive interference
        """
        ratio = opd / wavelength_nm
        nearest_half = round(2 * ratio) / 2
        error = abs(ratio - nearest_half)
        
        return error < tolerance
    
    @staticmethod
    def etalon_finesse(n: float, reflectance: float, thickness_um: float) -> Dict:
        """
        Calculate properties of Fabry-Perot etalon (air-gap interferometer)
        
        Args:
            n: Refractive index of gap
            reflectance: Reflectance of mirrors
            thickness_um: Gap thickness in micrometers
        
        Returns:
            Dictionary with etalon properties
        """
        # Finesse
        finesse = np.pi * np.sqrt(reflectance) / (1 - reflectance)
        
        # Free spectral range
        fsr_ghz = 3e8 / (2 * n * thickness_um * 1e-6) / 1e9  # GHz
        fsr_nm = 632.8 ** 2 / (2 * n * thickness_um * 1e3)  # nm at 632.8 nm
        
        # Resolving power
        resolving_power = fsr_nm * finesse
        
        return {
            'reflectance': reflectance,
            'finesse': finesse,
            'free_spectral_range_ghz': fsr_ghz,
            'free_spectral_range_nm': fsr_nm,
            'resolving_power_pm': resolving_power * 1000,  # Convert to pm
            'gap_thickness_um': thickness_um,
            'cavity_index': n
        }
