
La Optica is a free, open-source single-lens optics learning tool; scientific verification is in progress.

# 🔬 Optical Lens Simulator

An interactive Python application for designing optical lenses and simulating their behavior using fundamental optical physics principles.

## Features

### 🎯 Interactive Design
- **Question-Answer Based Interface**: Guided lens design wizard
- **Multiple Lens Types**: Biconvex, biconcave, plano-convex, plano-concave, meniscus
- **Material Library**: BK7, fused silica, crown glass (with custom options)
- **Environmental Support**: Air, water, oil, glass (with custom options)
- **Advanced Coatings**: 40 approximate coating models, including AR coatings, mirrors, beamsplitters, filters, eyewear coatings, surface treatments, photochromic and polarizing coatings
- **Editable Physical Geometry**: diameter, radius1, radius2, center thickness and edge thickness controls

### 📊 Simulation Capabilities
- **Snell's Law**: Accurate refraction calculations
- **Fresnel Coefficients**: Reflection and transmission analysis
- **Lensmaker Equation**: Focal length calculations
- **Dispersion Modeling**: Wavelength-dependent properties
- **Thin Film Interference**: Coating effects
- **Critical Angle & TIR**: Total internal reflection detection
- **Ray Tracing**: Parallel ray bundles with surface intersections, internal refraction, outgoing rays, low-intensity reflections and TIR paths
- **Focus Screen**: Rays terminate on a movable semi-transparent screen, with spot diagram metrics

### 🎨 Visualization
- **3D Interactive Lens**: Rotatable, zoomable semi-transparent lens geometry with visibly convex, concave, plano and meniscus surfaces
- **Ray Tracing Visualization**: Color-coded incident, refracted, and reflected rays
- **CAD-like 3D Controls**: Perspective/front/side/top/isometric camera presets, axes, grid, labels and ray layer toggles
- **2D Analysis Plots**: 
  - Wavelength vs refractive index (dispersion)
  - Incident angle vs refracted angle
  - Fresnel coefficients
  - Focal length comparison
  - Coating effects

### 💾 Data Management
- Save/load lens designs as JSON
- Export results as CSV
- Generate detailed reports
- Save 3D visualizations as HTML
- Batch processing capabilities

## Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package installer)

### Setup

1. **Clone or download the project**:
```bash
git clone https://github.com/efehabali/la-optica.git
cd la-optica
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install the package and build the C++ engine**:
```bash
pip install -e .
```

This step compiles the ray-tracing core, so you need a C++17 compiler: Visual Studio Build Tools on Windows, Xcode Command Line Tools on macOS, or GCC/Clang on Linux. Without it, the simulator and most of the tests will not run.

4. **Run the tests** (optional):
```bash
pip install pytest
python -m pytest
```

The dependency declarations are in `requirements.txt` and `pyproject.toml`. The native build and the test suite have been checked on Windows with Python 3.13. Other platforms and Python versions are untested.

## Quick Start

### Option 1: Interactive Menu
```bash
python -m optical_lens_simulator.main
```
Starts the Streamlit web interface.

### Option 2: CLI Mode
```bash
python -m optical_lens_simulator.main --cli
```

**CLI Workflow:**
1. Design → New Lens
2. Answer design questions (lens type, power, material, etc.)
3. Simulate → Run Simulation
4. View Results → Examine calculations
5. Export → Save as CSV/JSON/Report

### Option 3: Web Mode (Streamlit)
```bash
streamlit run optical_lens_simulator/app_streamlit.py
```

After `pip install -e .`, the console entry point is also available:

```bash
optical-lens-simulator
```

On Windows, double-click `run_app.bat` to start the Streamlit interface.

Optional executable packaging:

```bash
pip install pyinstaller
pyinstaller --onefile --name OpticalLensSimulator optical_lens_simulator/main.py
```

Note: for Streamlit apps, the most practical distribution is usually
`run_app.bat` plus `requirements.txt`.

**Web Interface Features:**
- Left sidebar: Design parameters
- Central area: 3D visualization
- Tabbed results: Properties, analysis, export
- Interactive controls: Rotation, zoom, pan

## Project Structure

```
optical_lens_simulator/
├── config.py                 # Configuration and constants
├── lens.py                   # Lens geometry and properties
├── ray.py                    # Ray representation and tracing
├── optics_core.py            # Core optical physics
├── dispersion.py             # Wavelength dispersion models
├── thin_film.py              # Coating and interference
├── interference.py           # General interference effects
├── simulation.py             # Main simulation engine
├── visualization_2d.py       # 2D plotting
├── visualization_3d.py       # 3D Plotly visualizations
├── io_utils.py              # File I/O operations
├── cli_designer.py          # CLI interface
├── app_streamlit.py         # Web interface
├── main.py                  # Entry point
├── requirements.txt         # Dependencies
├── README.md                # This file
├── results/                 # Output CSV/JSON results
├── output_figures/          # Saved plots and visualizations
└── saved_designs/           # Saved lens designs
```

## Physics Principles Implemented

### Geometry Model
The 3D lens is generated from radial sag profiles on the optical z-axis. The
front and back surfaces are scaled so that the requested `center_thickness_mm`
and `edge_thickness_mm` are visible in the model. Convex lenses should have a
thicker center than edge; concave lenses should have a thinner center than
edge. Plano surfaces keep one side flat, and meniscus lenses combine one
convex and one concave surface.

The simulator warns when a selected curvature radius is smaller than the lens
aperture, because a spherical surface cannot be formed physically in that
case. This is an educational approximation rather than a Zemax/Code V-grade
surface solver.

### Generic Lens Catalog
The Streamlit Lens & Geometry panel includes a `Catalog Lens` design mode with
starter presets such as generic 25 mm biconvex, plano-convex, biconcave,
meniscus and aspheric lenses. These are generic educational presets, not real
manufacturer datasheets. They are intended as convenient starting points; real
Thorlabs, Edmund Optics, Newport or other catalog data can be entered manually
later through the unlocked parameters.

### Aspheric Lens Support
Aspheric lens types include `aspheric_plano_convex`, `aspheric_biconvex` and
`aspheric_meniscus`. The surface sag model is:

```text
z(r) = (c r^2) / (1 + sqrt(1 - (1+k)c^2 r^2)) + A4 r^4 + A6 r^6 + A8 r^8 + A10 r^10
```

By default, aspheric support uses a fast approximation: the 3D mesh uses the
aspheric sag equation, focal length remains compatible with the existing
lensmaker workflow, and the spherical aberration estimate is reduced
empirically. Advanced aspheric ray tracing can be enabled experimentally; if it
cannot be applied robustly, the simulator falls back to the fast approximation
and reports a warning.

### Focus Screen and Spot Diagram
Each simulation places a screen plane behind the lens. For converging lenses,
`auto_place_screen_at_focus` places the screen at `focus_position_mm`. For a
diverging lens, the virtual focus is reported as `virtual_focus_position_mm`
and the screen stays behind the lens at the selected/default position.

Outgoing rays are intersected with the screen plane and their 3D traces stop at
that intersection. The screen records spot hits and reports:

- `screen_position_mm`
- `spot_centroid_x_mm`
- `spot_centroid_y_mm`
- `spot_rms_radius_mm`
- `spot_max_radius_mm`
- `number_of_rays_hitting_screen`
- `number_of_rays_missing_screen`
- `virtual_focus_position_mm` when applicable

If rays miss the screen or are lost to total internal reflection, the results
include a warning. White-light mode traces red, green and violet components
separately, so the screen can show chromatic spread directly.

### High-Accuracy Spot Analysis
`spot_analysis.py` contains the main quantitative spot diagram tools:

- pupil sampling: uniform grid, polar/ring, random, Sobol/quasi-random and Gaussian beam
- optimized best-focus plane search using coarse scan, fine scan and optional `scipy.optimize.minimize_scalar`
- RMS radius/diameter, geometric spot size, centroid, max radius and Airy disk ratio
- high-density spot maps with scatter, 2D heatmap, hexbin, RGB composite and marginal/radial histograms
- density statistics: peak density, peak location, uniformity, compactness, skewness, kurtosis and intensity-weighted RMS
- Airy disk comparison using `1.22 * wavelength_mm * f_number`
- approximate spherical aberration, coma, astigmatism, field curvature and chromatic focal shift metrics

The Streamlit Spot Analysis panel separates calculation rays from 3D display
rays. For example, `ray_count_calc` can be 100000 while `ray_count_display`
stays near 101, so the numerical spot analysis remains dense while the 3D
scene stays readable.

Ray presets are available for common workflows: Fast = 1000, Medium = 10000,
High = 50000 and Ultra = 100000. For large bundles, the simulator uses a
vectorized two-surface ray trace with analytic spherical intersections,
vector Snell refraction and a representative subset in the 3D scene.

`density_analysis.py` provides the colormap pipeline used by the Spot Map tab.
Supported colormaps include viridis, plasma, inferno, magma, turbo, jet, hot,
coolwarm, rainbow, spectral and grayscale. Density maps are normalized by
screen area and reported in rays/mm^2. Export writes `density_heatmap.png`,
`hexbin_map.png`, `rgb_spot_map.png`, `focus_scan.png` and
`spot_statistics.json`.

### 1. **Snell's Law**
$$n_1 \sin(\theta_1) = n_2 \sin(\theta_2)$$

Calculates refraction angle when light crosses optical interface.

### 2. **Fresnel Equations**
For s-polarized light:
$$r_s = \frac{n_1\cos(\theta_i) - n_2\cos(\theta_t)}{n_1\cos(\theta_i) + n_2\cos(\theta_t)}$$

For p-polarized light:
$$r_p = \frac{n_2\cos(\theta_i) - n_1\cos(\theta_t)}{n_2\cos(\theta_i) + n_1\cos(\theta_t)}$$

Determines reflection and transmission coefficients.

### 3. **Lensmaker Equation**
$$\frac{1}{f} = (n-1)\left[\frac{1}{R_1} - \frac{1}{R_2} + \frac{(n-1)d}{nR_1R_2}\right]$$

Calculates focal length from surface curvatures and material properties.

### 4. **Critical Angle & TIR**
$$\theta_c = \arcsin\left(\frac{n_2}{n_1}\right)$$

Determines when total internal reflection occurs.

### 5. **Dispersion**
Uses Sellmeier equation for wavelength-dependent refractive index:
$$n^2 = 1 + \frac{B_1\lambda^2}{\lambda^2-C_1} + \frac{B_2\lambda^2}{\lambda^2-C_2} + \frac{B_3\lambda^2}{\lambda^2-C_3}$$

### 6. **Thin Film Interference**
Transfer matrix method for multi-layer coatings:
$$r = \frac{r_1 + r_2e^{2i\delta}}{1 + r_1r_2e^{2i\delta}}$$

where $\delta = \frac{2\pi n t}{\lambda}$

### 7. **Approximate Coating Response**
`thin_film.py` exposes `ThinFilmCoating.coating_model()`, which returns
`reflectance`, `transmittance`, `absorption_loss` and coating metadata.

AR coatings reduce reflectance around their design band. Mirrors return high
reflectance, with aluminum strongest across UV/visible, silver strongest in
visible/NIR, and gold strongest in NIR/IR. Bandpass, longpass, shortpass,
notch, neutral density and dichroic filters use simple empirical wavelength
curves. Hydrophobic, oleophobic, scratch-resistant and anti-fog coatings apply
small optical losses and report themselves as surface treatments. Photochromic
coating darkens based on UV/intensity, and polarizing coatings respond
differently for s and p polarization.

Available coatings: `uncoated`, `single_layer_ar`, `broadband_ar`,
`v_coating_laser_ar`, `uv_ar`, `visible_ar`, `nir_ar`, `ir_ar`,
`high_reflector_dielectric`, `metallic_mirror_aluminum`,
`metallic_mirror_protected_aluminum`, `metallic_mirror_enhanced_aluminum`,
`metallic_mirror_uv_enhanced_aluminum`, `metallic_mirror_silver`,
`metallic_mirror_protected_silver`, `metallic_mirror_gold`,
`metallic_mirror_protected_gold`, `beamsplitter_50_50`,
`beamsplitter_70_30`, `polarizing_beamsplitter`, `dichroic_filter`,
`bandpass_filter`, `longpass_filter`, `shortpass_filter`, `notch_filter`,
`neutral_density_filter`, `hot_mirror_ir_reflecting`,
`cold_mirror_visible_reflecting`, `uv_blocking`, `ir_blocking`,
`uv400_eyewear`, `blue_light_blocking`, `scratch_resistant_hard_coat`,
`hydrophobic`, `oleophobic`, `anti_fog`, `photochromic`,
`polarizing_coating`, `custom_thin_film`, `multilayer_stack_custom`.

### Web Coating Customization
In the Streamlit sidebar, the Customize section lets users choose a coating
without editing code. Beginner Mode shows common coatings; Advanced Mode shows
the full coating list. Changing the coating reruns the simulation after an
initial run, so transmitted/reflected ray intensity, lens surface tint and the
results table update together.

Filter coatings expose wavelength parameters such as cutoff, center wavelength,
bandwidth and optical density. `custom_thin_film` exposes refractive index,
thickness and layer count. `multilayer_stack_custom` accepts a JSON layer list
with refractive index and `thickness_nm` fields.

The lens tint is only a visual cue: AR coatings appear subtly blue/violet,
mirror coatings more opaque, and filters tinted by their coating metadata. The
optical behavior is calculated in `thin_film.py`.

## Usage Examples

### Example 1: Simple Biconvex Lens
```
Design wizard prompts:
→ Lens Type: biconvex
→ Diopter: 2.0 (focal length ≈ 500 mm)
→ Material: BK7
→ Medium: air
→ Coating: anti-reflective
→ Light: green (532 nm)
→ Incident angle: 30°
→ Rays: 25
```

Results include:
- Focal point coordinates
- Fresnel coefficients (R ≈ 0.5%, T ≈ 99.5%)
- Ray refraction angles
- 3D visualization of lens and rays

### Example 2: Chromatic Aberration Analysis
```
Modify light source to analyze:
→ Red (650 nm): focal length ~500.2 mm
→ Green (532 nm): focal length 500.0 mm
→ Blue (450 nm): focal length ~499.8 mm
```

Visualizes wavelength-dependent focal length variation.

### Example 3: Total Internal Reflection
```
Design: glass lens, surrounded by air
→ Incident angle: 50° (above critical angle ~42°)
→ Result: TIR detected, no refracted ray
```

## Units Convention

| Quantity | Unit | Notes |
|----------|------|-------|
| Wavelength | nm | 300-1500 nm (UV to near-IR) |
| Focal Length | mm | Millimeters |
| Diopter | D | 1/focal_length_meters |
| Distance | mm | All spatial coordinates |
| Angle | degrees | 0-90 for incident angles |
| Refractive Index | dimensionless | n > 1 for normal materials |
| Intensity | 0-1 | Normalized to 1.0 |

## API Reference

### Core Classes

#### `Lens(properties: LensProperties)`
Represents an optical lens with geometry and properties.

```python
from optical_lens_simulator.lens import Lens, LensProperties
from optical_lens_simulator.config import MATERIALS, diopter_to_focal_length

props = LensProperties(
    lens_type='biconvex',
    focal_length_mm=500.0,
    material='BK7',
    surrounding_medium='air',
    diameter_mm=25.0,
    thickness_mm=5.0,
    coating='uncoated',
    wavelength_nm=589.0
)

lens = Lens(props)
mesh = lens.generate_3d_mesh()
focal_point = lens.get_focal_point()
```

#### `OpticalSimulation(simulation_input: SimulationInput)`
Main simulation engine.

```python
from optical_lens_simulator.simulation import OpticalSimulation, SimulationInput

sim_input = SimulationInput(
    lens_type='biconvex',
    diopter=2.0,
    material='BK7',
    medium='air',
    coating='single_layer_ar',
    wavelength_nm=532.0,
    incident_angle_deg=30.0,
    intensity=1.0,
    polarization='unpolarized',
    ray_count=25,
    beam_radius_mm=5.0,
    diameter_mm=25.0,
    center_thickness_mm=6.0,
    edge_thickness_mm=2.0,
    radius1_mm=40.0,
    radius2_mm=40.0
)

simulation = OpticalSimulation(sim_input)
results = simulation.run_simulation()
```

#### `OpticsCore`
Static methods for optical calculations.

```python
from optical_lens_simulator.optics_core import OpticsCore

# Snell's law
refracted_angle = OpticsCore.snells_law(n1=1.0, theta1_deg=30, n2=1.5)

# Fresnel coefficients
coeffs = OpticsCore.fresnel_coefficients(n1=1.0, n2=1.5, theta1_deg=30)

# Critical angle
theta_c = OpticsCore.critical_angle(n1=1.5, n2=1.0)

# Lensmaker equation
f = OpticsCore.lensmaker_equation(n_lens=1.5, n_medium=1.0, R1=500, R2=500)
```

## Output Files

### Results Directory
- `results_YYYYMMDD_HHMMSS.csv`: Tabular results
- `raytracing_YYYYMMDD_HHMMSS.csv`: Detailed ray data
- `spectrum_YYYYMMDD_HHMMSS.csv`: Spectral analysis

### Output Figures Directory
- `*.png`: 2D matplotlib figures
- `visualization_YYYYMMDD_HHMMSS.html`: Interactive 3D visualization

### Saved Designs Directory
- `design_YYYYMMDD_HHMMSS.json`: Lens design parameters
- `simulation_results.json`: Complete simulation output

## Advanced Features

### Custom Materials
Edit `config.py` to add custom materials with Sellmeier coefficients:

```python
MATERIALS['my_glass'] = {
    'name': 'Custom Glass',
    'sellmeier': {'B1': 1.0, 'B2': 0.25, 'B3': 1.0,
                  'C1': 0.006, 'C2': 0.02, 'C3': 100},
    'density': 2.5,
    'description': 'My custom optical glass'
}
```

### Batch Processing
```python
from optical_lens_simulator.simulation import OpticalSimulation, SimulationInput

wavelengths = [450, 532, 650]  # nm
angles = [0, 30, 45, 60]        # degrees

for wl in wavelengths:
    for angle in angles:
        sim_input = SimulationInput(
            wavelength_nm=wl,
            incident_angle_deg=angle,
            # ... other parameters
        )
        simulation = OpticalSimulation(sim_input)
        results = simulation.run_simulation()
        # Process results...
```

## Troubleshooting

### Issue: "Module not found" errors
**Solution**: Install all dependencies with `pip install -r requirements.txt`

### Issue: Streamlit port already in use
**Solution**: Use `streamlit run optical_lens_simulator/app_streamlit.py --server.port 8501`

### Issue: Total Internal Reflection showing unexpectedly
**Solution**: Check that incident angle exceeds critical angle. Calculate with `OpticsCore.critical_angle()`

### Issue: 3D visualization is slow
**Solution**: Reduce mesh resolution in `config.py`: `DEFAULT_SAMPLE_POINTS = 20`

## Performance Notes

- Ray tracing with 1000+ rays: ~1-2 seconds
- 3D mesh generation: <500ms
- Fresnel calculations: <1ms
- Full simulation (CLI): ~3-5 seconds

Optimize by:
- Reducing ray count
- Using lower mesh resolution
- Disabling unnecessary visualizations

## How it was made

Built with help from AI coding tools. Design decisions and checks are mine.

## License

Released under the MIT License. See the `LICENSE` file in the repository root.

## Contributing

Contributions welcome! Areas for enhancement:
- Additional lens types
- Aberration calculations
- Gradient index (GRIN) lenses
- Non-sequential ray tracing
- GPU acceleration

## References

1. **Hecht, E.** (2015). *Optics* (5th ed.). Pearson Education.
2. **Jenkins, F. A., & White, H. E.** (1957). *Fundamentals of Optics*. McGraw-Hill.
3. **Born, M., & Wolf, E.** (1959). *Principles of Optics*. Pergamon Press.
4. **Kingslake, R.** (1978). *Lens Design Fundamentals*. Academic Press.
5. **Malacara, D.** (1992). *Optical Shop Testing*. Wiley-Interscience.

## Support

For questions or issues:
1. Check this README thoroughly
2. Review example workflows
3. Check output error messages
4. Verify input parameters are valid
5. Test with default parameters first

## Version History

### v0.1.0 (Current)
- Initial release
- Core optical simulations
- CLI and web interfaces
- 2D and 3D visualizations
- CSV/JSON export

---

**Happy simulating! 🔬✨**
