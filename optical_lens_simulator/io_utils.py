"""
Input/Output utilities module
Handles saving and loading simulations, exporting results
"""

import json
import csv
import os
from typing import Dict, Any
from datetime import datetime
import numpy as np

from optical_lens_simulator import __version__


class IOUtils:
    """I/O operations for simulation data"""
    
    @staticmethod
    def save_design_json(design_data: Dict, filename: str = None) -> str:
        """
        Save lens design as JSON
        
        Args:
            design_data: Design parameters dictionary
            filename: Output filename (auto-generated if None)
        
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"design_{timestamp}.json"
        
        filepath = f"saved_designs/{filename}"
        os.makedirs("saved_designs", exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            return obj
        
        with open(filepath, 'w') as f:
            json.dump({**design_data, "app_version": __version__}, f, indent=2, default=convert_types)
        
        return filepath
    
    @staticmethod
    def load_design_json(filepath: str) -> Dict:
        """
        Load lens design from JSON
        
        Args:
            filepath: Path to JSON file
        
        Returns:
            Design parameters dictionary
        """
        with open(filepath, 'r') as f:
            design_data = json.load(f)
        
        return design_data
    
    @staticmethod
    def save_results_csv(results_dict: Dict, filename: str = None) -> str:
        """
        Save simulation results as CSV
        
        Args:
            results_dict: Results dictionary
            filename: Output filename (auto-generated if None)
        
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"results_{timestamp}.csv"
        
        filepath = f"results/{filename}"
        os.makedirs("results", exist_ok=True)
        
        # Flatten nested dictionaries for CSV
        flat_data = IOUtils._flatten_dict(results_dict)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            # Write headers and values
            writer.writerow(flat_data.keys())
            writer.writerow([str(v) for v in flat_data.values()])
        
        return filepath
    
    @staticmethod
    def save_raytracing_results(ray_results: Dict, wavelengths: list = None,
                               filename: str = None) -> str:
        """
        Save detailed ray tracing results
        
        Args:
            ray_results: Ray tracing results
            wavelengths: List of wavelengths analyzed
            filename: Output filename
        
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"raytracing_{timestamp}.csv"
        
        filepath = f"results/{filename}"
        os.makedirs("results", exist_ok=True)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'Wavelength_nm',
                'Incident_Angle_deg',
                'Reflection_Coeff',
                'Transmission_Coeff',
                'Refraction_Angle_deg',
                'Total_Internal_Reflection'
            ])
            
            # Data rows
            for key, value in ray_results.items():
                if isinstance(value, dict) and 'fresnel' in value:
                    writer.writerow([
                        key,
                        value.get('incident_angle', 'N/A'),
                        value['fresnel'].get('reflection', 0),
                        value['fresnel'].get('transmission', 0),
                        value.get('refraction_angle', 'N/A'),
                        value.get('tir', False)
                    ])
        
        return filepath
    
    @staticmethod
    def save_spectrum_analysis(spectrum_data: Dict, filename: str = None) -> str:
        """
        Save spectral analysis results
        
        Args:
            spectrum_data: Spectrum analysis dictionary
            filename: Output filename
        
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"spectrum_{timestamp}.csv"
        
        filepath = f"results/{filename}"
        os.makedirs("results", exist_ok=True)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow(['Wavelength_nm', 'Refractive_Index', 'Focal_Length_mm'])
            
            # Data
            wavelengths = spectrum_data.get('wavelengths_nm', [])
            refractive_indices = spectrum_data.get('refractive_indices', [])
            
            for i, (wl, n) in enumerate(zip(wavelengths, refractive_indices)):
                writer.writerow([wl, n, f"Calculated from n={n:.4f}"])
        
        return filepath
    
    @staticmethod
    def _flatten_dict(d: Dict, parent_key: str = '', sep: str = '_') -> Dict:
        """Flatten nested dictionary"""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(IOUtils._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, (list, np.ndarray)):
                items.append((new_key, str(v)))
            else:
                items.append((new_key, v))
        return dict(items)
    
    @staticmethod
    def generate_report(simulation_results: Dict, lens_config: Dict) -> str:
        """
        Generate human-readable report
        
        Args:
            simulation_results: Complete simulation results
            lens_config: Lens configuration
        
        Returns:
            Report text
        """
        report = []
        report.append("=" * 60)
        report.append("OPTICAL LENS SIMULATION REPORT")
        report.append("=" * 60)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Lens Configuration
        report.append("LENS CONFIGURATION")
        report.append("-" * 60)
        lens_props = simulation_results.get('lens_properties', {})
        for key, value in lens_props.items():
            report.append(f"{key:.<40} {value}")
        report.append("")
        
        # Optical Properties
        report.append("OPTICAL PROPERTIES")
        report.append("-" * 60)
        report.append(f"Refractive Index (Lens):............ {simulation_results.get('refractive_index_lens', 'N/A'):.6f}")
        report.append(f"Refractive Index (Medium):.......... {simulation_results.get('refractive_index_medium', 'N/A'):.6f}")
        report.append(f"Focal Point (x, y, z):............. {simulation_results.get('focal_point', [0, 0, 0])}")
        report.append(f"Critical Angle:.................... {simulation_results.get('critical_angle_deg', 0):.2f}°")
        report.append(f"Total Internal Reflection:......... {simulation_results.get('total_internal_reflection', False)}")
        report.append("")
        
        # Fresnel Coefficients
        report.append("FRESNEL COEFFICIENTS")
        report.append("-" * 60)
        fresnel = simulation_results.get('fresnel_coefficients', {})
        report.append(f"Reflectance:....................... {fresnel.get('reflectance', 0):.6f}")
        report.append(f"Transmittance:..................... {fresnel.get('transmittance', 0):.6f}")
        report.append(f"Absorptance:....................... {fresnel.get('absorptance', 0):.6f}")
        report.append("")
        
        # Ray Tracing Results
        report.append("RAY TRACING RESULTS")
        report.append("-" * 60)
        ray_results = simulation_results.get('ray_tracing', {})
        for key, value in ray_results.items():
            if not isinstance(value, (dict, list)):
                report.append(f"{key:.<40} {value}")
        report.append("")
        
        # Spectral Analysis
        report.append("SPECTRAL ANALYSIS")
        report.append("-" * 60)
        spectral = simulation_results.get('spectral_analysis', {})
        report.append(f"Spectral Range Analyzed:........... 400-700 nm")
        if spectral.get('dispersion'):
            report.append(f"Dispersion:........................ {spectral['dispersion']:.6f}")
        if spectral.get('focal_shift_chromatic'):
            report.append(f"Chromatic Focal Shift:............. {spectral['focal_shift_chromatic']:.4f} mm")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
    
    @staticmethod
    def export_visualization_data(viz_data: Dict, filename: str = None) -> str:
        """
        Export visualization data as JSON for web viewers
        
        Args:
            viz_data: Visualization data dictionary
            filename: Output filename
        
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"visualization_{timestamp}.json"
        
        filepath = f"output_figures/{filename}"
        os.makedirs("output_figures", exist_ok=True)
        
        def convert_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            return obj
        
        with open(filepath, 'w') as f:
            json.dump({**viz_data, "app_version": __version__}, f, indent=2, default=convert_types)
        
        return filepath
