"""Physical surface geometry and independent focal/spot reference checks."""
import math
import numpy as np
import pytest

from reference_optics import trace_lens, spot_statistics
from optical_lens_simulator.lens import create_lens_from_diopter
from optical_lens_simulator.config import get_medium_refractive_index
from optical_lens_simulator.packet_engine import trace_packets
from optical_lens_simulator.ray import Ray
from optical_lens_simulator.simulation import OpticalSimulation, SimulationInput


def make_simulation(**changes):
    inputs = dict(lens_type='biconvex', diopter=2., material='BK7', medium='air', coating='uncoated',
                  wavelength_nm=550., incident_angle_deg=0., intensity=1., polarization='unpolarized',
                  diameter_mm=25., center_thickness_mm=6., radius1_mm=40., radius2_mm=40., ray_count=101)
    return OpticalSimulation(SimulationInput(**(inputs | changes)))


def test_radii_define_physical_sag_and_edge_is_derived():
    lens = create_lens_from_diopter(2., radius1_mm=40., radius2_mm=40., center_thickness_mm=6., edge_thickness_mm=2.)
    heights = np.array([0., 4., 12.5])
    sag = 40. - np.sqrt(40. ** 2 - heights ** 2)
    front, back = lens._surface_profiles(heights)
    np.testing.assert_allclose(front, -3. + sag, atol=1e-12)
    np.testing.assert_allclose(back, 3. - sag, atol=1e-12)
    assert lens.properties.calculated_edge_thickness_mm == pytest.approx(6. - 2 * sag[-1])
    assert lens.properties.to_dict()['requested_edge_thickness_mm'] == 2.
    # The surface normal remains correct at the clear-aperture edge.
    normal = lens.surface_normal(1, 12.5, 0.)
    expected = np.array([12.5, 0., -math.sqrt(40. ** 2 - 12.5 ** 2)]) / 40.
    np.testing.assert_allclose(normal, expected, atol=1e-12)


@pytest.mark.parametrize('kind,power', [('biconvex', 2.), ('biconcave', -2.), ('plano_convex', 2.),
                                       ('plano_concave', -2.), ('meniscus', 2.)])
def test_automatic_radii_reproduce_target_power_in_air_and_water(kind, power):
    for medium in ['air', 'water']:
        lens = create_lens_from_diopter(power, lens_type=kind, medium=medium,
                                       radius1_mm=0., radius2_mm=0., center_thickness_mm=6.)
        assert lens.cardinal_properties()['effective_focal_length_mm'] == pytest.approx(1000 / power, rel=1e-10)


@pytest.mark.parametrize('changes', [
    {}, {'lens_type': 'plano_convex'}, {'lens_type': 'plano_concave', 'diopter': -2.},
    {'lens_type': 'biconcave', 'diopter': -2.}, {'medium': 'water'},
    {'lens_type': 'aspheric_plano_convex', 'conic_constant_k1': -1.},
])
def test_packet_focus_and_spot_match_independent_analytic_reference(changes):
    sim = make_simulation(**changes)
    r1, r2 = sim.lens.signed_radii()
    nl = sim.lens.properties.get_refractive_index()
    nm = get_medium_refractive_index(sim.input.medium)
    parabolic = changes.get('conic_constant_k1') == -1.
    heights = np.linspace(-5., 5., 41)
    origins = np.column_stack([heights, np.zeros(len(heights)), np.full(len(heights), -50.)])
    directions = np.tile([0., 0., 1.], (len(heights), 1))
    packet = trace_packets(sim.lens, origins, directions, nm, nl, 4.)
    assert packet['valid'].all()
    reference = spot_statistics(heights, r1, r2, 6., nl, nm, 80., parabolic)
    np.testing.assert_allclose(packet['exit'][:, [0, 2]], reference['exit_points'], atol=1e-9)
    np.testing.assert_allclose(packet['outgoing_directions'][:, [0, 2]], reference['directions'], atol=1e-10)
    rays = [Ray(origin, direction, 550., 1. / len(heights), 'unpolarized') for origin, direction in zip(origins, directions)]
    sim.input.auto_place_screen_at_focus = False
    sim.input.screen_position_mm = 80.
    output = sim._trace_rays(sim._apply_coating_effect(), rays)
    spot = output['spot_diagram']
    for actual, expected in [('spot_rms_radius_mm', 'rms_mm'), ('EE80_mm', 'EE80_mm'), ('EE90_mm', 'EE90_mm')]:
        assert spot[actual] == pytest.approx(reference[expected], rel=.01, abs=1e-8)
    if reference['focus_z_mm'] > 3.:
        assert output['screen']['best_focus_x_mm'] == pytest.approx(reference['focus_z_mm'], rel=.01)
    # Near-axis ray focus uses the rear vertex, while EFL uses the principal plane.
    point, direction = trace_lens(.001, r1, r2, 6., nl, nm, parabolic)
    paraxial_z = point[1] - point[0] * direction[1] / direction[0]
    cardinal = sim.lens.cardinal_properties()
    assert cardinal['paraxial_focus_z_mm'] == pytest.approx(paraxial_z, rel=.01)
    assert sim._focal_length_from_lensmaker() == pytest.approx(cardinal['effective_focal_length_mm'], rel=1e-12)


def test_aspheric_coefficient_is_in_physical_mm_without_normalization():
    lens = create_lens_from_diopter(2., lens_type='aspheric_plano_convex', radius1_mm=40.,
                                   center_thickness_mm=6., conic_constant_k1=-1., A4_1=1e-6)
    radius = np.array([0., 3., 9.])
    front, back = lens._surface_profiles(radius)
    np.testing.assert_allclose(front, -3 + radius ** 2 / 80 + 1e-6 * radius ** 4, atol=1e-12)
    np.testing.assert_allclose(back, 3., atol=1e-12)


@pytest.mark.parametrize('r1,r2', [(40., 0.), (0., 40.)])
def test_one_automatic_radius_resolves_target_with_other_radius_fixed(r1, r2):
    lens = create_lens_from_diopter(20., radius1_mm=r1, radius2_mm=r2, center_thickness_mm=6.)
    assert lens.cardinal_properties()['effective_focal_length_mm'] == pytest.approx(50., rel=1e-12)


@pytest.mark.parametrize('changes', [{'radius1_mm': 10.}, {'center_thickness_mm': .5},
                                    {'lens_type': 'aspheric_biconvex', 'conic_constant_k1': 20.}])
def test_impossible_geometry_is_reported(changes):
    with pytest.raises(ValueError):
        make_simulation(**changes)


def test_automatic_and_flat_surface_metadata_is_strict_json():
    import json
    lens = create_lens_from_diopter(0., lens_type='plano_convex', radius1_mm=0., radius2_mm=0.)
    encoded = json.dumps(lens.properties.to_dict(), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded['calculated_radius1_mm'] is None
    assert decoded['calculated_radius2_mm'] is None
