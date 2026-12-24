"""Export the active packet engine's standalone view and numerical records."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optical_lens_simulator.simulation import SimulationInput, OpticalSimulation
from optical_lens_simulator.packet_animation import render_document

output = Path(__file__).resolve().parent
parameters = SimulationInput(
    lens_type='biconvex', diopter=2., material='BK7', medium='air', coating='uncoated',
    wavelength_nm=550., incident_angle_deg=0., intensity=1., polarization='unpolarized',
    ray_count=101, beam_radius_mm=8., ray_count_display=11,
)
results = OpticalSimulation(parameters).run_simulation()
data = results['packet_animation']
record = {
    **data,
    'schema_version': 1,
    'context': {
        'engine': data['engine'],
        'app_version': data['app_version'],
        'wavelength_nm': data['wavelength_nm'],
        'material': data['material'],
        'medium': data['medium'],
        'lens_type': data['lens_type'],
        'lens_n': data['lens_n'],
        'medium_n': data['air_n'],
        'screen_mm': data['screen_mm'],
        'mesh': data['mesh'],
        'lens_properties': data.get('lens_properties'),
        'units': {'position': 'mm', 'time': 'ps', 'wavelength': 'nm'},
    },
}
(output / 'kayit.json').write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
(output / 'foton-uzay-zaman.html').write_text(render_document(data), encoding='utf-8')
(output / 'DENEY_KAYDI.md').write_text(
    '# Aktif foton motoru kayıtları\n\n'
    'Bu görünüm ana hesapta kullanılan packet_engine.py üzerinden üretilir. '
    'Kayıtlar kayit.json dosyasındadır. Lens yüzeyi, ortam, dalga boyu ve ekran konumu '
    'ana simülasyon çıktısından alınır. Arayüz seçili tasarım için aynı görünümü üretir.\n\n'
    'Geçiş öncesi deney ve ölçümler arsiv/eski_motor_2026-11-12_21-33-59/eski_motor.zip içindedir. '
    'Motor geçiş kontrolleri docs/motor_gecisi altında tutulur.\n', encoding='utf-8'
)
print('Active packet engine export completed.')
