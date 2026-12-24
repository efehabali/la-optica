"""Build the packet view from the active simulation's geometry and ray state."""

import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from plotly.offline import get_plotlyjs

try:
    from optical_lens_simulator import __version__
    from optical_lens_simulator.packet_engine import C_MM_PS, ENGINE_VERSION, trace_packets, sample_packet
    from optical_lens_simulator.config import get_medium_refractive_index
except ImportError:
    from __init__ import __version__
    from packet_engine import C_MM_PS, ENGINE_VERSION, trace_packets, sample_packet
    from config import get_medium_refractive_index


def animation_data(simulation, screen):
    trace = simulation.packet_trace
    valid = trace['valid'] & (trace['outgoing_directions'][:, 2] > 1e-10)
    valid &= trace['exit'][:, 2] < screen['screen_position_mm']
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return None
    radius = np.linalg.norm(trace['origins'][candidates, :2], axis=1)
    index = int(candidates[np.argmin(np.abs(radius - simulation.input.beam_radius_mm * .5))])
    n_lens = simulation.lens.properties.get_refractive_index()
    n_medium = get_medium_refractive_index(simulation.input.medium)
    runs = []
    for vacuum_step in (4., 1., .25, .05):
        single = trace_packets(
            simulation.lens, trace['origins'][index:index+1],
            trace['incident_directions'][index:index+1], n_medium, n_lens, vacuum_step
        )
        runs.append(dict(vacuum_step_mm=vacuum_step, dt_ps=single['dt_ps'],
                         rows=sample_packet(single, 0, screen['screen_position_mm'], n_medium, n_lens)))
    mesh = simulation.lens.generate_3d_mesh(samples=40)
    return dict(
        runs=runs,
        mesh={key:{axis:np.asarray(value).tolist() for axis,value in mesh[key].items()}
              for key in ('surface1', 'surface2')},
        lens_n=n_lens, air_n=n_medium, c_mm_ps=C_MM_PS,
        screen_mm=screen['screen_position_mm'], diameter_mm=simulation.input.diameter_mm,
        wavelength_nm=simulation.input.wavelength_nm, material=simulation.input.material,
        medium=simulation.input.medium, lens_type=simulation.input.lens_type,
        engine=ENGINE_VERSION, source_ray_index=index,
        app_version=__version__,
        lens_properties=simulation.lens.properties.to_dict(),
    )


@lru_cache(maxsize=1)
def _plotly_script():
    return get_plotlyjs()


def render_document(data):
    template = Path(__file__).parent / 'assets' / 'packet_view.html'
    script = template.with_suffix('.js').read_text(encoding='utf-8')
    return template.read_text(encoding='utf-8').replace('/*PACKET_SCRIPT*/', script).replace('/*DATA*/', json.dumps(data, ensure_ascii=False)).replace(
        '<!--PLOTLY-->', '<script>' + _plotly_script() + '</script>'
    )
