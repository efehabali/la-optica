"""Regressions for the shared packet engine and its time-step convergence."""
import math

import numpy as np
import pytest

from optical_lens_simulator.packet_engine import C_MM_PS, refract, trace_packets, surface_height
from optical_lens_simulator.simulation import SimulationInput, OpticalSimulation


class PlaneSlab:
    class Properties:
        diameter_mm = 100.
        center_thickness_mm = 5.
    properties = Properties()

    def _surface_profiles(self, radius):
        return np.full_like(radius, -2.5), np.full_like(radius, 2.5)


def simulation(**changes):
    defaults = dict(lens_type='biconvex', diopter=2., material='BK7', medium='air',
                    coating='uncoated', wavelength_nm=550., incident_angle_deg=0.,
                    intensity=1., polarization='unpolarized', ray_count=101,
                    ray_count_display=11)
    return OpticalSimulation(SimulationInput(**(defaults | changes)))


def test_plane_slab_has_analytic_snell_direction_displacement_and_time():
    theta = math.radians(30)
    direction = np.array([[math.sin(theta), 0., math.cos(theta)]])
    origin = np.array([[-10., 0., -30.]])
    result = trace_packets(PlaneSlab(), origin, direction, 1., 1.5, 4.)
    assert result['valid'][0]
    inside_angle = math.asin(math.sin(theta) / 1.5)
    entry_x = -10 + 27.5 * math.tan(theta)
    assert result['entry'][0, 0] == pytest.approx(entry_x, abs=1e-10)
    assert result['exit'][0, 0] == pytest.approx(entry_x + 5 * math.tan(inside_angle), abs=1e-10)
    np.testing.assert_allclose(result['outgoing_directions'], direction, atol=1e-12)
    travel_time = (27.5 / math.cos(theta) + 1.5 * 5 / math.cos(inside_angle)) / C_MM_PS
    assert result['exit_t_ps'][0] == pytest.approx(travel_time, abs=1e-9)


def test_total_internal_reflection_is_masked():
    theta = math.radians(60)
    _, valid = refract([[math.sin(theta), 0., math.cos(theta)]], [[0., 0., 1.]], 1.5, 1.)
    assert not valid[0]


@pytest.mark.parametrize('kind', ['biconvex', 'plano_convex', 'aspheric_biconvex', 'aspheric_meniscus'])
def test_time_step_convergence_same_rays_below_one_percent(kind):
    sim = simulation(lens_type=kind, conic_constant_k1=-1., A4_1=1e-6, incident_angle_deg=3.)
    rays = sim.ray_bundle.get_rays()
    origins = np.array([r.origin for r in rays])
    directions = np.array([r.direction for r in rays])
    n_lens = sim.lens.properties.get_refractive_index()
    traces = [trace_packets(sim.lens, origins, directions, 1.000293, n_lens, step)
              for step in (4., 1., .25)]
    reference = traces[-1]
    assert np.any(reference['valid'])
    for result in traces[:-1]:
        np.testing.assert_array_equal(result['valid'], reference['valid'])
        valid = result['valid']
        np.testing.assert_allclose(result['exit'][valid], reference['exit'][valid], atol=1e-8, rtol=.01)
        np.testing.assert_allclose(result['outgoing_directions'][valid], reference['outgoing_directions'][valid], atol=1e-9, rtol=.01)
    for surface, key, mask in [(1, 'entry', reference['entry_hit']), (2, 'exit', reference['exit_hit'])]:
        points = reference[key][mask]
        np.testing.assert_allclose(points[:, 2], surface_height(sim.lens, surface, points), atol=1e-8)


def test_bundle_partition_across_former_5000_threshold_is_identical():
    sim = simulation(ray_count=5001, lens_type='aspheric_biconvex', conic_constant_k1=-1.)
    rays = sim.ray_bundle.get_rays()
    origins = np.array([r.origin for r in rays])
    directions = np.array([r.direction for r in rays])
    n_lens = sim.lens.properties.get_refractive_index()
    full = trace_packets(sim.lens, origins, directions, 1.000293, n_lens)
    prefix = trace_packets(sim.lens, origins[:4999], directions[:4999], 1.000293, n_lens)
    np.testing.assert_array_equal(full['valid'][:4999], prefix['valid'])
    np.testing.assert_allclose(full['exit'][:4999], prefix['exit'], atol=1e-10)
    np.testing.assert_allclose(full['outgoing_directions'][:4999], prefix['outgoing_directions'], atol=1e-10)


@pytest.mark.parametrize('changes', [dict(incident_angle_deg=60.), dict(intensity=0.),
                                     dict(auto_place_screen_at_focus=False, screen_position_mm=90.,
                                          screen_width_mm=.1, screen_height_mm=.1, auto_screen_size=False)])
def test_misses_and_empty_energy_are_counted_once(changes):
    result = simulation(**changes).run_simulation()
    spot = result['spot_diagram']
    assert spot['number_of_rays_hitting_screen'] + spot['number_of_rays_missing_screen'] == 101
    assert result['ray_tracing']['engine'] == 'time-stepped-packets-v2'


def test_diverging_lens_keeps_virtual_focus_and_positive_observation_plane():
    result = simulation(lens_type='biconcave', diopter=-2., edge_thickness_mm=7.).run_simulation()
    assert result['screen']['virtual_focus_position_mm'] < 0
    assert result['screen']['screen_position_mm'] >= 50


def test_animation_is_time_ordered_with_one_entry_and_exit():
    result = simulation().run_simulation()
    assert result['screen']['screen_position_mm'] == result['screen']['best_focus_x_mm']
    for run in result['packet_animation']['runs']:
        records = run['rows']
        assert sum(row['event'] == 'giriş' for row in records) == 1
        assert sum(row['event'] == 'çıkış' for row in records) == 1
        assert all(b['t_ps'] > a['t_ps'] for a, b in zip(records, records[1:]))
        for a, b in zip(records, records[1:]):
            displacement = np.linalg.norm(np.array(b['p']) - a['p'])
            assert displacement == pytest.approx(C_MM_PS / a['n'] * (b['t_ps'] - a['t_ps']), abs=1e-8)
