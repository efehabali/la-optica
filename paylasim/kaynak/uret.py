"""Build the single offline viewer file for sharing."""
from pathlib import Path
from plotly.offline import get_plotlyjs

source = Path(__file__).resolve().parent
html = (source / 'goruntuleyici.html').read_text(encoding='utf-8')
script = (source / 'goruntuleyici.js').read_text(encoding='utf-8')
html = html.replace('/*VIEWER_SCRIPT*/', script)
html = html.replace('<!--PLOTLY-->', '<script>' + get_plotlyjs() + '</script>')
output = source.parent / 'Foton_Kaydi_Goruntuleyici.html'
output.write_text(html, encoding='utf-8')
print(output)
