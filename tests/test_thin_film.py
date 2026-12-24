import json

import pytest

from optical_lens_simulator.thin_film import ThinFilmCoating


def test_empty_stack_matches_normal_incidence_fresnel_reflectance():
    result = ThinFilmCoating.transfer_matrix_stack(
        n_incident=1.0,
        n_substrate=1.52,
        layers=[],
        wavelength_nm=550,
    )

    expected = ((1.0 - 1.52) / (1.0 + 1.52)) ** 2
    assert result["reflectance"] == pytest.approx(expected, rel=1e-12)
    assert result["transmittance"] == pytest.approx(1.0 - expected, rel=1e-12)
    assert result["absorption_loss"] == pytest.approx(0.0, abs=1e-12)


def test_quarter_wave_single_layer_reduces_reflectance_at_design_wavelength():
    n_incident = 1.0
    n_substrate = 1.52
    wavelength_nm = 550.0
    n_layer = (n_incident * n_substrate) ** 0.5
    thickness_nm = wavelength_nm / (4.0 * n_layer)

    coated = ThinFilmCoating.transfer_matrix_stack(
        n_incident,
        n_substrate,
        [{"n": n_layer, "thickness_nm": thickness_nm}],
        wavelength_nm,
    )
    uncoated = ThinFilmCoating.transfer_matrix_stack(
        n_incident,
        n_substrate,
        [],
        wavelength_nm,
    )

    assert coated["reflectance"] < 1e-8
    assert coated["reflectance"] < uncoated["reflectance"] / 1000.0
    assert coated["reflectance"] + coated["transmittance"] == pytest.approx(1.0, abs=1e-10)


def test_angle_dependent_s_and_p_polarization_differ():
    layers = [{"n": 1.38, "thickness_nm": 100.0}]
    s_result = ThinFilmCoating.transfer_matrix_stack(
        1.0, 1.52, layers, 550.0, incident_angle_deg=55.0, polarization="s_polarized"
    )
    p_result = ThinFilmCoating.transfer_matrix_stack(
        1.0, 1.52, layers, 550.0, incident_angle_deg=55.0, polarization="p_polarized"
    )

    assert abs(s_result["reflectance"] - p_result["reflectance"]) > 1e-3
    assert 0.0 <= s_result["reflectance"] <= 1.0
    assert 0.0 <= p_result["reflectance"] <= 1.0


def test_custom_thin_film_model_uses_transfer_matrix_metadata():
    result = ThinFilmCoating.coating_model(
        "custom_thin_film",
        550.0,
        parameters={
            "coating_refractive_index": 1.38,
            "coating_thickness_nm": 100.0,
            "layer_count": 1,
        },
    )

    assert result["metadata"]["method"] == "characteristic_matrix"
    assert result["metadata"]["layer_count"] == 1
    assert result["reflectance"] + result["transmittance"] + result["absorption_loss"] == pytest.approx(1.0)


def test_multilayer_stack_custom_uses_json_layers():
    layers = [
        {"n": 1.38, "thickness_nm": 100.0},
        {"n": 2.05, "thickness_nm": 70.0},
    ]
    result = ThinFilmCoating.coating_model(
        "multilayer_stack_custom",
        550.0,
        incident_angle_deg=12.0,
        parameters={"layers_json": json.dumps(layers)},
    )

    assert result["metadata"]["method"] == "characteristic_matrix"
    assert result["metadata"]["layer_count"] == 2
    assert 0.0 <= result["reflectance"] <= 1.0
    assert 0.0 <= result["transmittance"] <= 1.0
