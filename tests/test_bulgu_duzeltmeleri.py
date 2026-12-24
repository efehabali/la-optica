"""F-bulgularının düzeltme testleri (docs/bulgu_dogrulama/BULGU_SINIFLANDIRMA_2026-11-13.md).

Her test, düzeltmeden önce eski kodda BAŞARISIZ olacak şekilde yazıldı.
Referanslar uygulamadan bağımsızdır: Fresnel formülü, Abbe sayısı bağıntısı,
toplam enerjinin korunumu ve ağırlıklı RMS tanımı.
"""
import math

import numpy as np
import pytest

from optical_lens_simulator import config as C
from optical_lens_simulator.config import get_medium_refractive_index
from optical_lens_simulator.density_analysis import compute_density_map
from optical_lens_simulator.paraxial import thick_lens_cardinal
from optical_lens_simulator.simulation import OpticalSimulation, SimulationInput
from optical_lens_simulator.spot_analysis import compute_spot_metrics, estimate_aberrations_from_spot
from optical_lens_simulator.thin_film import ThinFilmCoating


def make_simulation(**changes):
    inputs = dict(lens_type='biconvex', diopter=2., material='BK7', medium='air', coating='uncoated',
                  wavelength_nm=550., incident_angle_deg=0., intensity=1., polarization='unpolarized',
                  diameter_mm=25., center_thickness_mm=6., radius1_mm=40., radius2_mm=40., ray_count=101)
    return OpticalSimulation(SimulationInput(**(inputs | changes)))


def fresnel_unpolarized(n1, n2, deg):
    ti = math.radians(deg)
    tt = math.asin(n1 * math.sin(ti) / n2)
    rs = ((n1 * math.cos(ti) - n2 * math.cos(tt)) / (n1 * math.cos(ti) + n2 * math.cos(tt))) ** 2
    rp = ((n2 * math.cos(ti) - n1 * math.cos(tt)) / (n2 * math.cos(ti) + n1 * math.cos(tt))) ** 2
    return 0.5 * (rs + rp)


# ---------------------------------------------------------------- F1
def test_f1_phase_retardation_uses_consistent_length_units():
    sim = make_simulation()
    result = sim.run_simulation()
    n = sim.lens.properties.get_refractive_index()
    t_mm = sim.lens.properties.center_thickness_mm
    expected = 2 * math.pi * (n - 1.0) * (t_mm * 1e6) / 550.0  # mm -> nm
    assert result['optical_path']['phase_retardation_rad'] == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------- F2
def _material_efl(material, wavelength_nm, sim):
    r1, r2 = sim.lens.signed_radii()
    n = C.get_material_refractive_index(material, wavelength_nm)
    n_medium = get_medium_refractive_index(sim.input.medium)
    return thick_lens_cardinal(n, n_medium, r1, r2, sim.lens.properties.center_thickness_mm)['effective_focal_length_mm']


@pytest.mark.parametrize('material', ['BK7', 'fused_silica', 'crown_glass'])
def test_f2_chromatic_shift_follows_paraxial_efl_at_each_wavelength(material):
    sim = make_simulation(material=material)
    result = sim.run_simulation()
    f_ref = _material_efl(material, 550., sim)
    expected = max(abs(_material_efl(material, w, sim) - f_ref) for w in [400, 450, 500, 600, 650, 700])
    assert result['spectral_analysis']['focal_shift_chromatic'] == pytest.approx(expected, rel=1e-9)


def test_f2_shift_matches_abbe_number_relation_independently():
    # Dünn lens bağıntısı: f(C) - f(F) ~= f_d / V,  V = (n_d - 1) / (n_F - n_C)
    sim = make_simulation(wavelength_nm=486.1)
    nd, nF, nC = (C.get_material_refractive_index('BK7', w) for w in (587.6, 486.1, 656.3))
    v_abbe = (nd - 1.0) / (nF - nC)
    f_d = _material_efl('BK7', 587.6, sim)
    shift = sim._calculate_chromatic_aberration(np.array([486.1, 656.3]))
    assert shift == pytest.approx(f_d / v_abbe, rel=0.10)


def test_f2_different_materials_give_different_chromatic_shift():
    values = {m: make_simulation(material=m).run_simulation()['spectral_analysis']['focal_shift_chromatic']
              for m in ['BK7', 'fused_silica', 'crown_glass']}
    assert len({round(v, 3) for v in values.values()}) == 3


# ---------------------------------------------------------------- F4
@pytest.mark.parametrize('angle', [0., 30., 60.])
def test_f4_uncoated_reflectance_is_fresnel_for_the_actual_indices(angle):
    r = ThinFilmCoating.coating_model('uncoated', 550., angle, n_substrate=1.5168, n_medium=1.0)
    assert r['reflectance'] == pytest.approx(fresnel_unpolarized(1.0, 1.5168, angle), rel=1e-9)
    assert r['reflectance'] + r['transmittance'] + r['absorption_loss'] == pytest.approx(1.0)


def test_f4_simulation_uses_lens_and_medium_index_for_uncoated_surface():
    refl = {}
    for material in ['BK7', 'fused_silica']:
        sim = make_simulation(material=material)
        result = sim.run_simulation()
        n = result['refractive_index_lens']
        expected = fresnel_unpolarized(result['refractive_index_medium'], n, 0.)
        assert result['coating_effect']['reflectance'] == pytest.approx(expected, rel=1e-9)
        refl[material] = result['coating_effect']['reflectance']
    assert refl['fused_silica'] < refl['BK7']  # düşük indis, düşük yansıma


# ---------------------------------------------------------------- F5
def test_f5_light_entering_a_denser_medium_never_reports_tir():
    result = make_simulation(incident_angle_deg=45.).run_simulation()
    assert result['total_internal_reflection'] is False
    assert result['ray_tracing']['tir_count'] == 0


@pytest.mark.parametrize('angle', [0., 20., 45., 60., 75.])
def test_f5_global_flag_agrees_with_packet_trace(angle):
    result = make_simulation(incident_angle_deg=angle).run_simulation()
    assert result['total_internal_reflection'] == (result['ray_tracing']['tir_count'] > 0)


# ---------------------------------------------------------------- F6
def _core_halo():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(0, 0.05, (1000, 2)), rng.normal(0, 1.0, (1000, 2))])
    inten = np.concatenate([np.ones(1000), np.full(1000, 0.01)])
    return pts, inten


def test_f6_rms_is_intensity_weighted_about_the_weighted_centroid():
    pts, inten = _core_halo()
    m = compute_spot_metrics(np.column_stack([pts, np.zeros(len(pts))]), intensities=inten)
    centroid = np.array([m['spot_centroid_x_mm'], m['spot_centroid_y_mm']])
    r2 = np.sum((pts - centroid) ** 2, axis=1)
    expected = math.sqrt(np.sum(inten * r2) / np.sum(inten))
    assert m['spot_rms_radius_mm'] == pytest.approx(expected, rel=1e-12)
    assert m['spot_rms_diameter_mm'] == pytest.approx(2 * expected, rel=1e-12)
    assert m['spot_rms_radius_mm'] > m['EE50_mm']  # RMS en az EE50 kadar olmalı, ama on kat değil


def test_f6_equal_weights_reproduce_the_plain_rms():
    rng = np.random.default_rng(1)
    pts = rng.normal(0, 0.3, (500, 2))
    m = compute_spot_metrics(np.column_stack([pts, np.zeros(500)]))
    c = pts.mean(axis=0)
    assert m['spot_rms_radius_mm'] == pytest.approx(math.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1))), rel=1e-12)


# ---------------------------------------------------------------- F7
def _uniform_disk(n=400000, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (n, 2))
    return u[np.hypot(*u.T) <= 1]


@pytest.mark.parametrize('bins', [50, 100, 200])
def test_f7_density_is_per_unit_area_and_independent_of_binning(bins):
    u = _uniform_disk()
    d = compute_density_map(u[:, 0], u[:, 1], bins=bins, range=[(-1, 1), (-1, 1)])
    c = (np.linspace(-1, 1, bins + 1)[:-1] + np.linspace(-1, 1, bins + 1)[1:]) / 2
    X, Y = np.meshgrid(c, c, indexing='ij')
    inner = d['density_grid'][np.hypot(X, Y) < 0.8].mean()
    assert inner == pytest.approx(len(u) / math.pi, rel=0.05)


def test_f7_density_integrates_to_total_intensity():
    rng = np.random.default_rng(2)
    y, z, w = rng.normal(0, 0.2, 5000), rng.normal(0, 0.2, 5000), rng.uniform(0.5, 1.5, 5000)
    d = compute_density_map(y, z, intensity=w, bins=64)
    dy = d['y_edges'][1] - d['y_edges'][0]
    dz = d['z_edges'][1] - d['z_edges'][0]
    assert float(np.sum(d['density_grid']) * dy * dz) == pytest.approx(float(np.sum(w)), rel=1e-9)


# ---------------------------------------------------------------- F8
def test_f8_honest_spot_statistic_names_exist_and_keep_legacy_values():
    rng = np.random.default_rng(3)
    blob = np.column_stack([rng.normal(0.3, 0.1, 4000), rng.normal(0, 0.1, 4000), np.zeros(4000)])
    a = estimate_aberrations_from_spot(blob)
    pairs = {
        'spot_centroid_offset_mm': 'coma_estimate',
        'spot_elongation_mm': 'astigmatism_estimate',
        'spot_halo_width_mm': 'spherical_aberration_estimate',
        'spot_radius_variance_mm2': 'field_curvature_estimate',
        'spot_decenter_ratio': 'distortion_estimate',
    }
    for honest, legacy in pairs.items():
        assert a[honest] == pytest.approx(a[legacy], rel=1e-12)
    assert 'not aberration coefficients' in estimate_aberrations_from_spot.__doc__


# ---------------------------------------------------------------- F9
def test_f9_j1_matches_known_reference_values_and_has_no_jump_at_3():
    from scipy import special
    from optical_lens_simulator.interference import scipy_j1
    # Abramowitz & Stegun tablosundan bağımsız değerler: J1(1)=0.4400505857, J1(2)=0.5767248078, J1(3)=0.3390589585
    np.testing.assert_allclose(scipy_j1(np.array([1.0, 2.0, 3.0])), [0.4400505857, 0.5767248078, 0.3390589585], atol=1e-9)
    xs = np.linspace(0.01, 12, 2000)
    assert np.max(np.abs(scipy_j1(xs) - special.j1(xs))) < 1e-12
    assert abs(float(scipy_j1(np.array([2.9999]))[0]) - float(scipy_j1(np.array([3.0001]))[0])) < 1e-3


def test_f9_airy_pattern_has_its_first_dark_ring_at_the_first_zero_of_j1():
    from optical_lens_simulator.interference import scipy_j1
    v0 = 3.8317059702
    assert (2 * float(scipy_j1(np.array([v0]))[0]) / v0) ** 2 < 1e-9
    assert (2 * float(scipy_j1(np.array([1e-6]))[0]) / 1e-6) ** 2 == pytest.approx(1.0, rel=1e-9)
