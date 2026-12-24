"""
3D Visualization module
Creates 3D interactive plots using Plotly
"""

import numpy as np  # type: ignore[import]
import plotly.graph_objects as go  # type: ignore[import]
from typing import Dict, List, Tuple
import os
try:
    from optical_lens_simulator.config import COATINGS, wavelength_to_rgb
except ImportError:  # pragma: no cover - direct script fallback
    from config import COATINGS, wavelength_to_rgb


class Visualization3D:
    """3D visualization utilities using Plotly"""
    
    @staticmethod
    def create_lens_3d(mesh_data: Dict, focal_point: Tuple[float, float, float] = None,
                      lens_name: str = "Lens", coating_key: str = 'uncoated',
                      show_optical_axis: bool = True, show_axes: bool = True,
                      show_grid: bool = False, show_labels: bool = True,
                      view_mode: str = "Isometric View") -> go.Figure:
        """
        Create 3D mesh of lens
        
        Args:
            mesh_data: Dictionary with 'surface1' and 'surface2' containing X, Y, Z
            focal_point: Coordinates of focal point
            lens_name: Name of lens
        
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        diameter = mesh_data.get('diameter_mm', 25.0) if mesh_data else 25.0
        z_extent = max(60.0, diameter * 3.0)
        style = Visualization3D.coating_visual_style(coating_key)

        # Front surface
        if 'surface1' in mesh_data:
            surface1 = mesh_data['surface1']
            fig.add_trace(go.Surface(
                x=surface1['X'], y=surface1['Y'], z=surface1['Z'],
                name='Front Surface',
                colorscale=[[0, style['surface_rgba_low']], [1, style['surface_rgba_high']]],
                opacity=style['opacity'],
                showscale=False
            ))
        
        # Back surface
        if 'surface2' in mesh_data:
            surface2 = mesh_data['surface2']
            fig.add_trace(go.Surface(
                x=surface2['X'], y=surface2['Y'], z=surface2['Z'],
                name='Back Surface',
                colorscale=[[0, style['surface_rgba_low']], [1, style['surface_rgba_high']]],
                opacity=max(0.35, style['opacity'] - 0.08),
                showscale=False
            ))

        Visualization3D._add_lens_edge(fig, mesh_data, style['edge_rgba'])
        
        # Add focal point
        if focal_point:
            fig.add_trace(go.Scatter3d(
                x=[focal_point[0]], y=[focal_point[1]], z=[focal_point[2]],
                mode='markers+text' if show_labels else 'markers',
                marker=dict(size=8, color='red'),
                text=['F'],
                textposition='top center',
                name='Focal Point',
                showlegend=True
            ))
        
        if show_optical_axis:
            fig.add_trace(go.Scatter3d(
                x=[0, 0], y=[0, 0], z=[-z_extent, z_extent],
                mode='lines',
                line=dict(color='black', width=2, dash='dash'),
                name='Optical Axis',
                showlegend=True
            ))

        if show_axes:
            Visualization3D.add_scene_axes(fig, z_extent, diameter, show_labels)
        if show_grid:
            Visualization3D.add_grid_plane(fig, z_extent, diameter)
        
        # Update layout
        fig.update_layout(
            title=f'3D Lens Visualization: {lens_name}',
            dragmode='orbit',
            scene=dict(
                xaxis_title='Y lens height (mm)',
                yaxis_title='Z lens depth (mm)',
                zaxis_title='X optical axis (mm)',
                aspectmode='data',
                camera=Visualization3D.camera_for_view(view_mode)
            ),
            width=900,
            height=700,
            showlegend=True,
            hovermode='closest'
        )
        
        return fig

    @staticmethod
    def coating_visual_style(coating_key: str) -> Dict:
        data = COATINGS.get(coating_key, COATINGS.get('uncoated', {}))
        category = data.get('category', 'basic')
        color = data.get('visual_color', '#b7d8ff').lstrip('#')
        r, g, b = tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))
        opacity = 0.58
        if category == 'mirror':
            opacity = 0.78
        elif category == 'filter':
            opacity = 0.64
        elif category == 'ar':
            r, g, b = 150, 165, 255
        return {
            'surface_rgba_low': f'rgba({r},{g},{b},0.35)',
            'surface_rgba_high': f'rgba({min(255, r + 45)},{min(255, g + 45)},{min(255, b + 45)},0.76)',
            'edge_rgba': f'rgba({r},{g},{b},0.50)',
            'opacity': opacity
        }

    @staticmethod
    def _add_lens_edge(fig: go.Figure, mesh_data: Dict, edge_color: str = 'rgba(120,200,255,0.45)'):
        if not mesh_data or 'surface1' not in mesh_data or 'surface2' not in mesh_data:
            return
        s1 = mesh_data['surface1']
        s2 = mesh_data['surface2']
        x_edge = s1['X'][:, -1]
        y_edge = s1['Y'][:, -1]
        z1_edge = s1['Z'][:, -1]
        z2_edge = s2['Z'][:, -1]
        for idx in range(len(x_edge) - 1):
            fig.add_trace(go.Mesh3d(
                x=[x_edge[idx], x_edge[idx + 1], x_edge[idx + 1], x_edge[idx]],
                y=[y_edge[idx], y_edge[idx + 1], y_edge[idx + 1], y_edge[idx]],
                z=[z1_edge[idx], z1_edge[idx + 1], z2_edge[idx + 1], z2_edge[idx]],
                i=[0, 0], j=[1, 2], k=[2, 3],
                color=edge_color,
                opacity=0.42,
                name='Lens Edge',
                showscale=False,
                showlegend=False
            ))

    @staticmethod
    def create_screen_plane(position_mm: float, width_mm: float, height_mm: float,
                            show_grid: bool = False) -> Dict:
        half_w = width_mm / 2.0
        half_h = height_mm / 2.0
        return {
            'X': np.array([[-half_w, half_w], [-half_w, half_w]]),
            'Y': np.array([[-half_h, -half_h], [half_h, half_h]]),
            'Z': np.array([[position_mm, position_mm], [position_mm, position_mm]]),
            'position_mm': position_mm,
            'width_mm': width_mm,
            'height_mm': height_mm,
            'show_grid': show_grid
        }

    @staticmethod
    def add_screen_to_figure(fig: go.Figure, screen: Dict, spot_diagram: Dict = None,
                             show_screen: bool = True, show_spot_diagram: bool = True,
                             show_grid: bool = False) -> go.Figure:
        if not show_screen or not screen:
            return fig
        plane = Visualization3D.create_screen_plane(
            screen.get('screen_position_mm', 50.0),
            screen.get('screen_width_mm', 40.0),
            screen.get('screen_height_mm', 40.0),
            show_grid
        )
        fig.add_trace(go.Surface(
            x=plane['X'], y=plane['Y'], z=plane['Z'],
            colorscale=[[0, 'rgba(140,170,200,0.24)'], [1, 'rgba(190,220,245,0.38)']],
            opacity=0.36,
            showscale=False,
            name='Best Focus Screen'
        ))
        hw, hh, z = plane['width_mm'] / 2.0, plane['height_mm'] / 2.0, plane['position_mm']
        fig.add_trace(go.Scatter3d(
            x=[0], y=[hh * 1.08], z=[z],
            mode='text',
            text=['Best Focus Screen'],
            textposition='middle center',
            name='Best Focus Screen Label',
            showlegend=False
        ))
        border = np.array([[-hw, -hh, z], [hw, -hh, z], [hw, hh, z], [-hw, hh, z], [-hw, -hh, z]])
        fig.add_trace(go.Scatter3d(
            x=border[:, 0], y=border[:, 1], z=border[:, 2],
            mode='lines',
            line=dict(color='rgba(70,95,120,0.95)', width=4),
            name='Screen Border',
            showlegend=False
        ))
        if show_grid:
            for gx in np.linspace(-hw, hw, 5):
                fig.add_trace(go.Scatter3d(x=[gx, gx], y=[-hh, hh], z=[z, z], mode='lines',
                                           line=dict(color='rgba(80,110,140,0.25)', width=1),
                                           showlegend=False, hoverinfo='skip'))
            for gy in np.linspace(-hh, hh, 5):
                fig.add_trace(go.Scatter3d(x=[-hw, hw], y=[gy, gy], z=[z, z], mode='lines',
                                           line=dict(color='rgba(80,110,140,0.25)', width=1),
                                           showlegend=False, hoverinfo='skip'))
        if show_spot_diagram and spot_diagram:
            spots = spot_diagram.get('spots', [])
            if spots:
                fig.add_trace(go.Scatter3d(
                    x=[s['x_mm'] for s in spots],
                    y=[s['y_mm'] for s in spots],
                    z=[s['z_mm'] for s in spots],
                    mode='markers',
                    marker=dict(
                        size=[max(3, 18 * np.sqrt(max(s.get('intensity', 0.03), 0.03))) for s in spots],
                        color=[Visualization3D._wavelength_to_plotly_color(s.get('wavelength', 550)) for s in spots],
                        opacity=0.92
                    ),
                    name='Screen Spots'
                ))
        return fig

    @staticmethod
    def add_scene_axes(fig: go.Figure, optical_extent: float, diameter: float, show_labels: bool = True):
        axis_len = max(optical_extent, diameter * 2.0)
        fig.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[-axis_len, axis_len], mode='lines+text' if show_labels else 'lines',
                                   line=dict(color='#d62728', width=3), text=['', 'X'], name='X optical axis', showlegend=False))
        fig.add_trace(go.Scatter3d(x=[-diameter, diameter], y=[0, 0], z=[0, 0], mode='lines+text' if show_labels else 'lines',
                                   line=dict(color='#2ca02c', width=3), text=['', 'Y'], name='Y height', showlegend=False))
        fig.add_trace(go.Scatter3d(x=[0, 0], y=[-diameter, diameter], z=[0, 0], mode='lines+text' if show_labels else 'lines',
                                   line=dict(color='#1f77b4', width=3), text=['', 'Z'], name='Z depth', showlegend=False))
        fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode='markers+text' if show_labels else 'markers',
                                   marker=dict(size=5, color='black'), text=['O'], name='Origin', showlegend=False))

    @staticmethod
    def add_grid_plane(fig: go.Figure, optical_extent: float, diameter: float):
        z_values = np.linspace(-optical_extent, optical_extent, 9)
        x_values = np.linspace(-diameter, diameter, 7)
        for z in z_values:
            fig.add_trace(go.Scatter3d(x=[-diameter, diameter], y=[0, 0], z=[z, z], mode='lines',
                                       line=dict(color='rgba(120,120,120,0.18)', width=1),
                                       showlegend=False, hoverinfo='skip'))
        for x in x_values:
            fig.add_trace(go.Scatter3d(x=[x, x], y=[0, 0], z=[-optical_extent, optical_extent], mode='lines',
                                       line=dict(color='rgba(120,120,120,0.18)', width=1),
                                       showlegend=False, hoverinfo='skip'))

    @staticmethod
    def camera_for_view(view_mode: str) -> Dict:
        cameras = {
            'Perspective View': dict(eye=dict(x=1.6, y=1.8, z=1.1), up=dict(x=0, y=0, z=1)),
            'Front View': dict(eye=dict(x=0, y=2.6, z=0), up=dict(x=0, y=0, z=1)),
            'Side View': dict(eye=dict(x=2.6, y=0, z=0), up=dict(x=0, y=0, z=1)),
            'Top View': dict(eye=dict(x=0, y=0, z=2.8), up=dict(x=0, y=1, z=0)),
            'Isometric View': dict(eye=dict(x=1.7, y=1.5, z=1.2), up=dict(x=0, y=0, z=1)),
        }
        return cameras.get(view_mode, cameras['Isometric View'])
    
    @staticmethod
    def add_rays_to_figure(fig: go.Figure, ray_data: Dict,
                          color_map: Dict = None) -> go.Figure:
        """
        Add ray traces to 3D figure
        
        Args:
            fig: Existing Plotly figure
            ray_data: Dictionary with ray information
            color_map: Optional mapping of wavelength to color
        
        Returns:
            Updated figure
        """
        rays = ray_data.get('rays', [])
        
        for i, ray in enumerate(rays):
            origin = np.array(ray['origin'])
            direction = np.array(ray['direction'])
            wavelength = ray.get('wavelength', 550)
            
            # Ray endpoints
            ray_length = 60
            endpoint = origin + direction * ray_length
            
            # Determine color from wavelength
            if color_map and wavelength in color_map:
                color = color_map[wavelength]
            else:
                color = Visualization3D._wavelength_to_plotly_color(wavelength)
            
            fig.add_trace(go.Scatter3d(
                x=[origin[0], endpoint[0]],
                y=[origin[1], endpoint[1]],
                z=[origin[2], endpoint[2]],
                mode='lines+markers',
                line=dict(color=color, width=3),
                marker=dict(size=[6, 4]),
                name=f'Ray {i+1} ({wavelength}nm)',
                showlegend=(i < 3)  # Show first 3 in legend
            ))
        
        return fig

    @staticmethod
    def add_ray_paths_to_figure(fig: go.Figure, ray_paths: List[Dict],
                                ray_markers: Dict = None, show_internal_rays: bool = True,
                                show_reflected_rays: bool = True, show_labels: bool = True,
                                ray_opacity: float = 0.82, ray_line_width: float = 3.0) -> go.Figure:
        """Add segmented traced rays with separate incident/internal/outgoing/reflected styles."""
        styles = {
            'incident': {'dash': 'solid', 'name': 'Incident rays', 'color': 'rgba(80,170,255,1.0)', 'boost': 0.95},
            'inside': {'dash': 'solid', 'name': 'Refracted inside lens', 'color': 'rgba(120,255,190,1.0)', 'boost': 0.72},
            'outgoing': {'dash': 'solid', 'name': 'Outgoing rays', 'color': 'rgba(255,210,80,1.0)', 'boost': 0.9},
            'reflected': {'dash': 'dot', 'name': 'Reflected rays', 'color': 'rgba(255,110,110,1.0)', 'boost': 0.48},
            'tir': {'dash': 'dash', 'name': 'Total internal reflection', 'color': 'rgba(255,60,60,1.0)', 'boost': 0.8},
        }
        grouped = {key: {'x': [], 'y': [], 'z': [], 'intensities': []} for key in styles}
        for path in ray_paths:
            pts = np.array(path.get('points', []), dtype=float)
            if pts.shape[0] < 2:
                continue
            kind = path.get('kind', 'incident')
            if kind == 'inside' and not show_internal_rays:
                continue
            if kind == 'reflected' and not show_reflected_rays:
                continue
            if kind not in grouped:
                grouped[kind] = {'x': [], 'y': [], 'z': [], 'intensities': []}
            intensity = max(0.03, float(path.get('intensity', 1.0)))
            grouped[kind]['x'].extend(pts[:, 0].tolist() + [None])
            grouped[kind]['y'].extend(pts[:, 1].tolist() + [None])
            grouped[kind]['z'].extend(pts[:, 2].tolist() + [None])
            grouped[kind]['intensities'].append(intensity)

        for kind, data in grouped.items():
            if not data['x']:
                continue
            style = styles.get(kind, styles['incident'])
            mean_i = float(np.mean(data['intensities'])) if data['intensities'] else 1.0
            width = max(1.0, float(ray_line_width)) * (0.75 + 0.6 * np.sqrt(min(1.0, mean_i)))
            opacity = min(1.0, max(0.03, float(ray_opacity)) * style.get('boost', 0.8))
            fig.add_trace(go.Scatter3d(
                x=data['x'], y=data['y'], z=data['z'],
                mode='lines',
                line=dict(color=style.get('color'), width=width, dash=style.get('dash', 'solid')),
                opacity=opacity,
                name=style.get('name', kind),
                legendgroup=kind,
                showlegend=show_labels,
                hovertemplate=f'{kind}<br>x: %{{x:.2f}} mm<br>y: %{{y:.2f}} mm<br>z: %{{z:.2f}} mm<extra></extra>'
            ))

        if ray_markers:
            marker_specs = [
                ('surface1', 'Surface 1 refraction', '#111111', 3),
                ('surface2', 'Surface 2 refraction', '#444444', 3),
                ('tir', 'TIR point', '#ff3b30', 5),
            ]
            for key, name, color, size in marker_specs:
                pts = np.array(ray_markers.get(key, []), dtype=float)
                if pts.size == 0:
                    continue
                fig.add_trace(go.Scatter3d(
                    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                    mode='markers',
                    marker=dict(size=size, color=color),
                    name=name,
                    showlegend=show_labels
                ))
        return fig
    
    @staticmethod
    def create_ray_paths(ray_paths: List[List[np.ndarray]],
                        wavelengths: List[float] = None,
                        lens_info: Dict = None) -> go.Figure:
        """
        Create figure showing ray paths through optical system
        
        Args:
            ray_paths: List of ray paths, each path is list of points
            wavelengths: Wavelengths corresponding to rays
            lens_info: Optional lens information
        
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        for i, path in enumerate(ray_paths):
            path_array = np.array(path)
            
            wavelength = wavelengths[i] if wavelengths and i < len(wavelengths) else 550
            color = Visualization3D._wavelength_to_plotly_color(wavelength)
            
            fig.add_trace(go.Scatter3d(
                x=path_array[:, 0],
                y=path_array[:, 1],
                z=path_array[:, 2],
                mode='lines+markers',
                line=dict(color=color, width=2),
                marker=dict(size=4),
                name=f'Ray {wavelength}nm',
                hovertemplate='<b>Ray Path</b><br>x: %{x:.2f}<br>y: %{y:.2f}<br>z: %{z:.2f}<extra></extra>'
            ))
        
        # Add optical axis
        fig.add_trace(go.Scatter3d(
            x=[-100, 100],
            y=[0, 0],
            z=[0, 0],
            mode='lines',
            line=dict(color='black', width=1, dash='dash'),
            name='Optical Axis',
            showlegend=True
        ))
        
        fig.update_layout(
            title='Ray Propagation Through Lens',
            scene=dict(
                xaxis_title='X (mm)',
                yaxis_title='Y (mm)',
                zaxis_title='Z (mm)',
                aspectmode='auto'
            ),
            width=900,
            height=700,
            hovermode='closest',
            showlegend=True
        )
        
        return fig
    
    @staticmethod
    def create_interactive_lens_explorer(lens_properties: Dict,
                                         spectral_data: Dict = None,
                                         mesh_data: Dict = None) -> go.Figure:
        """
        Create interactive 3D lens explorer with multiple panels
        
        Args:
            lens_properties: Lens properties dictionary
            spectral_data: Spectral analysis data
            mesh_data: 3D mesh data
        
        Returns:
            Plotly figure with subplots
        """
        fig = Visualization3D.create_lens_3d(mesh_data, 
                                            lens_name=lens_properties.get('lens_type', 'Lens'))
        
        # Add annotations with lens properties
        annotations_text = []
        for key, value in lens_properties.items():
            if not isinstance(value, dict) and not isinstance(value, list):
                if isinstance(value, float):
                    annotations_text.append(f"{key}: {value:.4f}")
                else:
                    annotations_text.append(f"{key}: {value}")
        
        # Add text annotation
        annotations_text_str = "<br>".join(annotations_text[:5])
        fig.add_annotation(
            text=annotations_text_str,
            xref="paper", yref="paper",
            x=0.02, y=0.98,
            showarrow=False,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="black",
            borderwidth=1,
            font=dict(size=10),
            align="left"
        )
        
        return fig
    
    @staticmethod
    def create_comparison_plot(comparison_data: Dict) -> go.Figure:
        """
        Create 3D comparison plot for multiple conditions
        
        Args:
            comparison_data: Dictionary with comparison results
        
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # This would typically compare focal points, aberrations, etc.
        # Implementation depends on specific comparison data structure
        
        fig.update_layout(
            title='Optical System Comparison',
            scene=dict(
                xaxis_title='Condition 1',
                yaxis_title='Condition 2',
                zaxis_title='Result Parameter'
            )
        )
        
        return fig
    
    @staticmethod
    def _wavelength_to_plotly_color(wavelength_nm: float) -> str:
        """
        Convert wavelength to hex color for Plotly
        
        Args:
            wavelength_nm: Wavelength in nm
        
        Returns:
            Hex color string
        """
        if wavelength_nm == 'white':
            return '#ffffff'
        rgb = wavelength_to_rgb(float(wavelength_nm))
        return '#%02x%02x%02x' % tuple(int(np.clip(c, 0, 1) * 255) for c in rgb)

        # Map common wavelengths to colors
        wavelength_color_map = {
            405: '#8B00FF',  # Violet
            450: '#0000FF',  # Blue
            488: '#00FFFF',  # Cyan
            532: '#00FF00',  # Green
            590: '#FFFF00',  # Yellow
            650: '#FF0000',  # Red
            730: '#8B0000',  # Dark Red
        }
        
        # Find closest wavelength
        if wavelength_nm in wavelength_color_map:
            return wavelength_color_map[wavelength_nm]
        
        # Find nearest
        closest = min(wavelength_color_map.keys(), key=lambda x: abs(x - wavelength_nm))
        return wavelength_color_map[closest]
    
    @staticmethod
    def save_interactive_html(fig: go.Figure, filepath: str):
        """
        Save interactive Plotly figure as HTML
        
        Args:
            fig: Plotly figure
            filepath: Output HTML filepath
        """
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        fig.write_html(filepath)
    
    @staticmethod
    def create_spectral_3d_plot(wavelengths: np.ndarray,
                               angles: np.ndarray,
                               intensity_data: np.ndarray) -> go.Figure:
        """
        Create 3D surface plot of intensity vs wavelength and angle
        
        Args:
            wavelengths: Array of wavelengths in nm
            angles: Array of incident angles in degrees
            intensity_data: 2D array of intensities
        
        Returns:
            Plotly surface figure
        """
        # Create meshgrid
        wavelength_grid, angle_grid = np.meshgrid(wavelengths, angles)
        
        fig = go.Figure(data=[go.Surface(
            x=wavelength_grid,
            y=angle_grid,
            z=intensity_data,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Intensity")
        )])
        
        fig.update_layout(
            title='Spectral Intensity Response',
            scene=dict(
                xaxis_title='Wavelength (nm)',
                yaxis_title='Incident Angle (°)',
                zaxis_title='Intensity'
            ),
            width=900,
            height=700
        )
        
        return fig
    
    @staticmethod
    def export_3d_scene_to_json(scene_data: Dict, filepath: str):
        """
        Export 3D scene data to JSON for external viewers
        
        Args:
            scene_data: Dictionary with 3D scene data
            filepath: Output JSON filepath
        """
        import json
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        with open(filepath, 'w') as f:
            json.dump(scene_data, f, indent=2, default=convert_numpy)
