"""Generic starter catalog lenses.

These are not manufacturer datasheets. They are convenient presets that users
can edit or replace with manually entered Thorlabs/Edmund/Newport data later.
"""

from typing import Dict, List


LENS_CATALOG: Dict[str, Dict] = {
    "generic_biconvex_25mm_50mm": {
        "catalog_id": "generic_biconvex_25mm_50mm",
        "display_name": "Generic biconvex 25 mm, f=50 mm",
        "manufacturer": "Generic",
        "lens_type": "biconvex",
        "material": "BK7",
        "diameter_mm": 25.0,
        "focal_length_mm": 50.0,
        "optical_power_diopter": 20.0,
        "radius1_mm": 50.0,
        "radius2_mm": 50.0,
        "center_thickness_mm": 7.0,
        "edge_thickness_mm": 2.0,
        "coating": "broadband_ar",
        "wavelength_design_nm": 587.6,
        "numerical_aperture_estimate": 0.24,
        "notes": "Generic educational preset; not manufacturer data.",
    },
    "generic_biconvex_25mm_100mm": {
        "catalog_id": "generic_biconvex_25mm_100mm",
        "display_name": "Generic biconvex 25 mm, f=100 mm",
        "manufacturer": "Generic",
        "lens_type": "biconvex",
        "material": "BK7",
        "diameter_mm": 25.0,
        "focal_length_mm": 100.0,
        "optical_power_diopter": 10.0,
        "radius1_mm": 100.0,
        "radius2_mm": 100.0,
        "center_thickness_mm": 5.5,
        "edge_thickness_mm": 2.0,
        "coating": "broadband_ar",
        "wavelength_design_nm": 587.6,
        "numerical_aperture_estimate": 0.12,
        "notes": "Generic educational preset; not manufacturer data.",
    },
    "generic_plano_convex_25mm_50mm": {
        "catalog_id": "generic_plano_convex_25mm_50mm",
        "display_name": "Generic plano-convex 25 mm, f=50 mm",
        "manufacturer": "Generic",
        "lens_type": "plano_convex",
        "material": "BK7",
        "diameter_mm": 25.0,
        "focal_length_mm": 50.0,
        "optical_power_diopter": 20.0,
        "radius1_mm": 25.8,
        "radius2_mm": 0.0,
        "center_thickness_mm": 6.5,
        "edge_thickness_mm": 2.0,
        "coating": "broadband_ar",
        "wavelength_design_nm": 587.6,
        "numerical_aperture_estimate": 0.24,
        "notes": "Generic educational preset; not manufacturer data.",
    },
    "generic_plano_convex_25mm_100mm": {
        "catalog_id": "generic_plano_convex_25mm_100mm",
        "display_name": "Generic plano-convex 25 mm, f=100 mm",
        "manufacturer": "Generic",
        "lens_type": "plano_convex",
        "material": "BK7",
        "diameter_mm": 25.0,
        "focal_length_mm": 100.0,
        "optical_power_diopter": 10.0,
        "radius1_mm": 51.6,
        "radius2_mm": 0.0,
        "center_thickness_mm": 4.8,
        "edge_thickness_mm": 2.0,
        "coating": "broadband_ar",
        "wavelength_design_nm": 587.6,
        "numerical_aperture_estimate": 0.12,
        "notes": "Generic educational preset; not manufacturer data.",
    },
    "generic_biconcave_25mm_-50mm": {
        "catalog_id": "generic_biconcave_25mm_-50mm",
        "display_name": "Generic biconcave 25 mm, f=-50 mm",
        "manufacturer": "Generic",
        "lens_type": "biconcave",
        "material": "BK7",
        "diameter_mm": 25.0,
        "focal_length_mm": -50.0,
        "optical_power_diopter": -20.0,
        "radius1_mm": 50.0,
        "radius2_mm": 50.0,
        "center_thickness_mm": 2.0,
        "edge_thickness_mm": 6.5,
        "coating": "uncoated",
        "wavelength_design_nm": 587.6,
        "numerical_aperture_estimate": 0.24,
        "notes": "Generic educational preset; not manufacturer data.",
    },
    "generic_meniscus_25mm_100mm": {
        "catalog_id": "generic_meniscus_25mm_100mm",
        "display_name": "Generic meniscus 25 mm, f=100 mm",
        "manufacturer": "Generic",
        "lens_type": "meniscus",
        "material": "BK7",
        "diameter_mm": 25.0,
        "focal_length_mm": 100.0,
        "optical_power_diopter": 10.0,
        "radius1_mm": 45.0,
        "radius2_mm": 85.0,
        "center_thickness_mm": 4.5,
        "edge_thickness_mm": 2.8,
        "coating": "broadband_ar",
        "wavelength_design_nm": 587.6,
        "numerical_aperture_estimate": 0.12,
        "notes": "Generic educational preset; not manufacturer data.",
    },
    "generic_aspheric_25mm_50mm": {
        "catalog_id": "generic_aspheric_25mm_50mm",
        "display_name": "Generic aspheric plano-convex 25 mm, f=50 mm",
        "manufacturer": "Generic",
        "lens_type": "aspheric_plano_convex",
        "material": "BK7",
        "diameter_mm": 25.0,
        "focal_length_mm": 50.0,
        "optical_power_diopter": 20.0,
        "radius1_mm": 25.8,
        "radius2_mm": 0.0,
        "center_thickness_mm": 6.2,
        "edge_thickness_mm": 2.0,
        "coating": "broadband_ar",
        "wavelength_design_nm": 587.6,
        "numerical_aperture_estimate": 0.24,
        "notes": "Generic aspheric starter preset; not manufacturer data.",
    },
}


def catalog_options() -> List[str]:
    return list(LENS_CATALOG.keys())


def get_catalog_lens(catalog_id: str) -> Dict:
    return dict(LENS_CATALOG[catalog_id])


def catalog_to_design(catalog_id: str) -> Dict:
    lens = get_catalog_lens(catalog_id)
    return {
        "lens_type": lens["lens_type"],
        "diopter": lens["optical_power_diopter"],
        "focal_length_mm": lens["focal_length_mm"],
        "material": lens["material"],
        "coating": lens["coating"],
        "diameter_mm": lens["diameter_mm"],
        "center_thickness_mm": lens["center_thickness_mm"],
        "edge_thickness_mm": lens["edge_thickness_mm"],
        "radius1_mm": lens["radius1_mm"],
        "radius2_mm": lens["radius2_mm"],
        "wavelength_nm": int(round(lens["wavelength_design_nm"])),
    }
