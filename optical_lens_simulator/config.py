"""
Configuration and constants for the Optical Lens Simulator
Units: wavelength in nm, distances in mm, angles in degrees
"""

import math
from typing import Dict, Tuple

# ============ MATERIAL DATABASE ============
MATERIALS = {
    'BK7': {
        'name': 'BK7 Glass',
        'sellmeier': {'B1': 1.03961212, 'B2': 0.231792344, 'B3': 1.01046945,
                      'C1': 6.00069867e-3, 'C2': 2.00179144e-2, 'C3': 103.560653},
        'density': 2.51,  # g/cm³
        'description': 'Borosilicate crown glass'
    },
    'fused_silica': {
        'name': 'Fused Silica',
        'sellmeier': {'B1': 0.6961663, 'B2': 0.4079426, 'B3': 0.8974794,
                      'C1': 4.67914826e-3, 'C2': 1.35120631e-2, 'C3': 97.9340025},
        'density': 2.20,
        'description': 'Fused quartz/silica'
    },
    'crown_glass': {
        'name': 'Crown Glass',
        'sellmeier': {'B1': 1.0061, 'B2': 0.2375, 'B3': 1.0109,
                      'C1': 5.28e-3, 'C2': 1.66e-2, 'C3': 140.4},
        'density': 2.50,
        'description': 'Optical crown glass'
    }
}

# ============ MEDIUM DATABASE ============
MEDIUMS = {
    'air': {
        'name': 'Air',
        'refractive_index': 1.0,
        'description': 'Standard atmosphere at sea level'
    },
    'water': {
        'name': 'Water',
        'refractive_index': 1.333,
        'description': 'Pure water at 20°C'
    },
    'oil': {
        'name': 'Immersion Oil',
        'refractive_index': 1.515,
        'description': 'Typical immersion oil'
    },
    'glass': {
        'name': 'Glass',
        'refractive_index': 1.52,
        'description': 'Generic optical glass'
    }
}

# ============ COATING DATABASE ============
COATINGS = {
    'uncoated': {'name': 'Uncoated', 'category': 'basic', 'description': 'No coating'},
    'single_layer_ar': {'name': 'Single-layer AR', 'category': 'ar', 'design_wavelength_nm': 550, 'description': 'Quarter-wave anti-reflection coating'},
    'broadband_ar': {'name': 'Broadband AR', 'category': 'ar', 'description': 'Approximate visible broadband anti-reflection stack'},
    'v_coating_laser_ar': {'name': 'V-coating laser AR', 'category': 'ar', 'design_wavelength_nm': 532, 'description': 'Narrow-band low reflection near laser wavelength'},
    'uv_ar': {'name': 'UV AR', 'category': 'ar', 'band_nm': (300, 400), 'description': 'Anti-reflection coating optimized for UV'},
    'visible_ar': {'name': 'Visible AR', 'category': 'ar', 'band_nm': (420, 700), 'description': 'Anti-reflection coating optimized for visible wavelengths'},
    'nir_ar': {'name': 'NIR AR', 'category': 'ar', 'band_nm': (700, 1100), 'description': 'Anti-reflection coating optimized for near IR'},
    'ir_ar': {'name': 'IR AR', 'category': 'ar', 'band_nm': (1100, 5000), 'description': 'Anti-reflection coating optimized for IR'},
    'high_reflector_dielectric': {'name': 'High reflector dielectric', 'category': 'mirror', 'description': 'Multilayer dielectric high reflector'},
    'metallic_mirror_aluminum': {'name': 'Aluminum mirror', 'category': 'mirror', 'metal': 'aluminum', 'description': 'Broadband aluminum mirror'},
    'metallic_mirror_protected_aluminum': {'name': 'Protected aluminum mirror', 'category': 'mirror', 'metal': 'aluminum', 'protected': True, 'description': 'Aluminum mirror with protective overcoat'},
    'metallic_mirror_enhanced_aluminum': {'name': 'Enhanced aluminum mirror', 'category': 'mirror', 'metal': 'aluminum', 'enhanced': True, 'description': 'Enhanced visible aluminum mirror'},
    'metallic_mirror_uv_enhanced_aluminum': {'name': 'UV-enhanced aluminum mirror', 'category': 'mirror', 'metal': 'aluminum', 'uv_enhanced': True, 'description': 'Aluminum mirror optimized for UV'},
    'metallic_mirror_silver': {'name': 'Silver mirror', 'category': 'mirror', 'metal': 'silver', 'description': 'High visible/NIR silver mirror'},
    'metallic_mirror_protected_silver': {'name': 'Protected silver mirror', 'category': 'mirror', 'metal': 'silver', 'protected': True, 'description': 'Silver mirror with protective overcoat'},
    'metallic_mirror_gold': {'name': 'Gold mirror', 'category': 'mirror', 'metal': 'gold', 'description': 'Gold mirror with strong NIR/IR reflectance'},
    'metallic_mirror_protected_gold': {'name': 'Protected gold mirror', 'category': 'mirror', 'metal': 'gold', 'protected': True, 'description': 'Gold mirror with protective overcoat'},
    'beamsplitter_50_50': {'name': 'Beamsplitter 50/50', 'category': 'beamsplitter', 'ratio': (0.50, 0.50), 'description': 'Approximate 50/50 beamsplitter'},
    'beamsplitter_70_30': {'name': 'Beamsplitter 70/30', 'category': 'beamsplitter', 'ratio': (0.30, 0.70), 'description': 'Approximate 70% transmission, 30% reflection beamsplitter'},
    'polarizing_beamsplitter': {'name': 'Polarizing beamsplitter', 'category': 'polarizing', 'description': 'Polarization-dependent beamsplitter'},
    'dichroic_filter': {'name': 'Dichroic filter', 'category': 'filter', 'cut_nm': 560, 'description': 'Transmits shorter wavelengths and reflects longer wavelengths'},
    'bandpass_filter': {'name': 'Bandpass filter', 'category': 'filter', 'center_nm': 550, 'bandwidth_nm': 80, 'description': 'Transmits a wavelength band'},
    'longpass_filter': {'name': 'Longpass filter', 'category': 'filter', 'cut_on_nm': 550, 'description': 'Transmits wavelengths above cut-on'},
    'shortpass_filter': {'name': 'Shortpass filter', 'category': 'filter', 'cut_off_nm': 550, 'description': 'Transmits wavelengths below cut-off'},
    'notch_filter': {'name': 'Notch filter', 'category': 'filter', 'center_nm': 532, 'bandwidth_nm': 35, 'description': 'Rejects a narrow wavelength band'},
    'neutral_density_filter': {'name': 'Neutral density filter', 'category': 'filter', 'optical_density': 0.6, 'description': 'Reduces transmission across wavelengths'},
    'hot_mirror_ir_reflecting': {'name': 'Hot mirror IR reflecting', 'category': 'filter', 'cut_nm': 700, 'description': 'Reflects IR and transmits visible'},
    'cold_mirror_visible_reflecting': {'name': 'Cold mirror visible reflecting', 'category': 'filter', 'cut_nm': 700, 'description': 'Reflects visible and transmits IR'},
    'uv_blocking': {'name': 'UV blocking', 'category': 'filter', 'cut_nm': 400, 'description': 'Blocks UV wavelengths'},
    'ir_blocking': {'name': 'IR blocking', 'category': 'filter', 'cut_nm': 700, 'description': 'Blocks IR wavelengths'},
    'uv400_eyewear': {'name': 'UV400 eyewear', 'category': 'eyewear', 'cut_nm': 400, 'description': 'Eyewear coating that blocks UV up to 400 nm'},
    'blue_light_blocking': {'name': 'Blue light blocking', 'category': 'eyewear', 'description': 'Partially attenuates violet/blue light'},
    'scratch_resistant_hard_coat': {'name': 'Scratch-resistant hard coat', 'category': 'surface', 'description': 'Mechanical hard coat with small optical loss'},
    'hydrophobic': {'name': 'Hydrophobic', 'category': 'surface', 'description': 'Water-repellent surface treatment'},
    'oleophobic': {'name': 'Oleophobic', 'category': 'surface', 'description': 'Oil-repellent surface treatment'},
    'anti_fog': {'name': 'Anti-fog', 'category': 'surface', 'description': 'Fog-resistant surface treatment'},
    'photochromic': {'name': 'Photochromic', 'category': 'adaptive', 'description': 'Transmission darkens with UV exposure'},
    'polarizing_coating': {'name': 'Polarizing coating', 'category': 'polarizing', 'description': 'Polarization-selective absorbing/transmitting coating'},
    'custom_thin_film': {'name': 'Custom thin film', 'category': 'custom', 'description': 'Editable approximate thin-film placeholder'},
    'multilayer_stack_custom': {'name': 'Multilayer stack custom', 'category': 'custom', 'description': 'Editable approximate multilayer stack placeholder'}
}

BEGINNER_COATINGS = [
    'uncoated', 'single_layer_ar', 'broadband_ar',
    'high_reflector_dielectric', 'blue_light_blocking', 'uv400_eyewear'
]

COATING_VISUALS = {
    'basic': '#b7d8ff',
    'ar': '#9fb7ff',
    'mirror': '#c8c8d0',
    'beamsplitter': '#b7e3ff',
    'filter': '#8fc7ff',
    'eyewear': '#8fb8ff',
    'surface': '#d6edf6',
    'adaptive': '#8b6baf',
    'polarizing': '#7aa0c4',
    'custom': '#9bd4c2'
}

for coating_key, coating_data in COATINGS.items():
    category = coating_data.get('category', 'basic')
    coating_data.setdefault('display_name', coating_data.get('name', coating_key))
    coating_data.setdefault('beginner_visible', coating_key in BEGINNER_COATINGS)
    coating_data.setdefault('optical_effect', category)
    coating_data.setdefault('visual_color', COATING_VISUALS.get(category, '#b7d8ff'))
    coating_data.setdefault('default_parameters', {})
    if category == 'filter':
        coating_data['default_parameters'].update({
            'cutoff_wavelength_nm': coating_data.get('cut_nm', coating_data.get('cut_on_nm', coating_data.get('cut_off_nm', 550))),
            'center_wavelength_nm': coating_data.get('center_nm', 550),
            'bandwidth_nm': coating_data.get('bandwidth_nm', 80),
            'optical_density': coating_data.get('optical_density', 0.6)
        })
    elif coating_key == 'custom_thin_film':
        coating_data['default_parameters'].update({
            'coating_refractive_index': 1.38,
            'coating_thickness_nm': 100.0,
            'layer_count': 1
        })
    elif coating_key == 'multilayer_stack_custom':
        coating_data['default_parameters'].update({
            'layers_json': '[{"n": 1.38, "thickness_nm": 100}, {"n": 2.05, "thickness_nm": 70}]'
        })

# ============ LIGHT PROPERTIES DATABASE ============
LIGHT_COLORS = {
    'red': {'wavelength': 650, 'hex': '#FF0000', 'rgb': (1.0, 0.0, 0.0)},
    'orange': {'wavelength': 590, 'hex': '#FFA500', 'rgb': (1.0, 0.65, 0.0)},
    'yellow': {'wavelength': 580, 'hex': '#FFFF00', 'rgb': (1.0, 1.0, 0.0)},
    'green': {'wavelength': 532, 'hex': '#00FF00', 'rgb': (0.0, 1.0, 0.0)},
    'cyan': {'wavelength': 488, 'hex': '#00FFFF', 'rgb': (0.0, 1.0, 1.0)},
    'blue': {'wavelength': 450, 'hex': '#0000FF', 'rgb': (0.0, 0.0, 1.0)},
    'violet': {'wavelength': 405, 'hex': '#8B00FF', 'rgb': (0.55, 0.0, 1.0)},
}

POLARIZATION_TYPES = {
    's_polarized': 'S-polarized (perpendicular to plane of incidence)',
    'p_polarized': 'P-polarized (parallel to plane of incidence)',
    'unpolarized': 'Unpolarized light'
}

# ============ LENS TYPES ============
LENS_TYPES = {
    'biconvex': 'Biconvex (both surfaces convex)',
    'biconcave': 'Biconcave (both surfaces concave)',
    'plano_convex': 'Plano-convex (one flat, one convex)',
    'plano_concave': 'Plano-concave (one flat, one concave)',
    'meniscus': 'Meniscus (one convex, one concave)',
    'aspheric_plano_convex': 'Aspheric plano-convex',
    'aspheric_biconvex': 'Aspheric biconvex',
    'aspheric_meniscus': 'Aspheric meniscus'
}

# ============ PHYSICAL CONSTANTS ============
CONSTANTS = {
    'c': 3e8,  # Speed of light in m/s
    'h': 6.62607015e-34,  # Planck constant in J⋅s
    'k_B': 1.380649e-23,  # Boltzmann constant in J/K
}

# ============ SIMULATION PARAMETERS ============
DEFAULT_LENS_DIAMETER = 25.0  # mm
DEFAULT_LENS_THICKNESS = 5.0  # mm
DEFAULT_FOCAL_LENGTH = 500.0  # mm (2 diopter = 1/0.5 = 2)
DEFAULT_SAMPLE_POINTS = 30  # For mesh generation

# ============ HELPER FUNCTIONS ============
def get_material_refractive_index(material: str, wavelength_nm: float) -> float:
    """
    Calculate refractive index using Sellmeier equation
    
    Args:
        material: Material name (must be in MATERIALS)
        wavelength_nm: Wavelength in nanometers
    
    Returns:
        Refractive index at given wavelength
    """
    if material not in MATERIALS:
        raise ValueError(f"Unknown material: {material}")
    
    mat = MATERIALS[material]['sellmeier']
    wavelength_um = wavelength_nm / 1000.0  # Convert to micrometers
    
    n_squared = 1.0
    n_squared += mat['B1'] * wavelength_um**2 / (wavelength_um**2 - mat['C1'])
    n_squared += mat['B2'] * wavelength_um**2 / (wavelength_um**2 - mat['C2'])
    n_squared += mat['B3'] * wavelength_um**2 / (wavelength_um**2 - mat['C3'])
    
    return math.sqrt(n_squared)


def get_medium_refractive_index(medium: str, wavelength_nm: float = 589) -> float:
    """
    Get refractive index of a medium
    
    Args:
        medium: Medium name (must be in MEDIUMS)
        wavelength_nm: Wavelength in nm (for future wavelength-dependent calculations)
    
    Returns:
        Refractive index
    """
    if medium not in MEDIUMS:
        raise ValueError(f"Unknown medium: {medium}")
    
    return MEDIUMS[medium]['refractive_index']


def diopter_to_focal_length(diopter: float) -> float:
    """Convert diopter to focal length in mm"""
    if diopter == 0:
        return float('inf')
    return 1000.0 / diopter  # Result in mm


def focal_length_to_diopter(focal_length_mm: float) -> float:
    """Convert focal length in mm to diopter"""
    if focal_length_mm == 0:
        return float('inf')
    return 1000.0 / focal_length_mm


def wavelength_to_rgb(wavelength_nm: float) -> Tuple[float, float, float]:
    """
    Convert wavelength to RGB color for visualization
    Approximate conversion based on visible spectrum
    """
    if wavelength_nm < 380:
        return (0.5, 0.0, 0.5)  # Violet
    elif wavelength_nm < 450:
        wavelength = wavelength_nm
        a = (450 - wavelength) / (450 - 380)
        return (1 - a * 0.5, 0, 1)
    elif wavelength_nm < 495:
        wavelength = wavelength_nm
        a = (495 - wavelength) / (495 - 450)
        return (0, a, 1)
    elif wavelength_nm < 570:
        wavelength = wavelength_nm
        a = (570 - wavelength) / (570 - 495)
        return (0, 1, 1 - a)
    elif wavelength_nm < 590:
        wavelength = wavelength_nm
        a = (590 - wavelength) / (590 - 570)
        return (a, 1, 0)
    elif wavelength_nm < 620:
        wavelength = wavelength_nm
        a = (620 - wavelength) / (620 - 590)
        return (1, 1 - a * 0.5, 0)
    elif wavelength_nm < 750:
        return (1, 0, 0)  # Red
    else:
        return (0.5, 0, 0)  # Deep red


# ============ VALIDATION FUNCTIONS ============
def validate_diopter(diopter: float) -> bool:
    """Validate diopter value"""
    return isinstance(diopter, (int, float)) and diopter != 0


def validate_wavelength(wavelength_nm: float) -> bool:
    """Validate wavelength in nm"""
    return 300 <= wavelength_nm <= 1500


def validate_angle(angle_deg: float) -> bool:
    """Validate angle in degrees"""
    return 0 <= angle_deg <= 90


def validate_intensity(intensity: float) -> bool:
    """Validate intensity value"""
    return 0 < intensity <= 1.0


def validate_ray_count(ray_count: int) -> bool:
    """Validate ray count"""
    return isinstance(ray_count, int) and 1 <= ray_count <= 1000


def validate_beam_width(beam_width_mm: float) -> bool:
    """Validate beam width in mm"""
    return 0 < beam_width_mm <= 50.0
