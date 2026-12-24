"""Paraxial cardinal data for a lens in the same medium on both sides.

The ray vector is (height, n * angle). Curvature is positive when the
surface's center of curvature lies in the positive optical-axis direction.
"""
import math


def thick_lens_cardinal(n_lens, n_medium, radius1, radius2, center_thickness):
    curvature1 = 0. if math.isinf(radius1) else 1. / radius1
    curvature2 = 0. if math.isinf(radius2) else 1. / radius2
    power1 = (n_lens - n_medium) * curvature1
    power2 = (n_medium - n_lens) * curvature2
    translation = center_thickness / n_lens
    a = 1. - translation * power1
    b = translation
    c = -power1 - power2 + translation * power1 * power2
    d = 1. - translation * power2
    if abs(c) < 1e-15:
        focal = back_focal = rear_plane = focus_z = math.inf
    else:
        focal = -n_medium / c
        back_focal = -n_medium * a / c
        rear_plane = center_thickness / 2 + back_focal - focal
        focus_z = center_thickness / 2 + back_focal
    return {
        'effective_focal_length_mm': focal,
        'back_focal_length_mm': back_focal,
        'rear_principal_plane_z_mm': rear_plane,
        'paraxial_focus_z_mm': focus_z,
        'optical_power_diopter': 1000. / focal if math.isfinite(focal) and focal else 0.,
        'ray_matrix': [[a, b], [c, d]],
    }
