"""
2D Visualization module
Creates 2D plots and graphs
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, Tuple, Optional
import os


class Visualization2D:
    """2D plotting utilities"""
    
    @staticmethod
    def plot_wavelength_vs_refractive_index(wavelengths: np.ndarray,
                                            refractive_indices: np.ndarray,
                                            material_name: str = "Material",
                                            save_path: str = None) -> plt.Figure:
        """
        Plot refractive index vs wavelength (dispersion curve)
        
        Args:
            wavelengths: Wavelength array in nm
            refractive_indices: Refractive index array
            material_name: Material name for title
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(wavelengths, refractive_indices, 'b-', linewidth=2, label=material_name)
        ax.scatter(wavelengths, refractive_indices, c='blue', s=50, alpha=0.5)
        
        # Mark common wavelengths
        common_wavelengths = {
            'Violet': 405,
            'Blue': 450,
            'Green': 532,
            'Red': 650
        }
        
        for color_name, wl in common_wavelengths.items():
            idx = np.argmin(np.abs(wavelengths - wl))
            if abs(wavelengths[idx] - wl) < 50:
                ax.plot(wavelengths[idx], refractive_indices[idx], 'o', markersize=8)
                ax.annotate(color_name, (wavelengths[idx], refractive_indices[idx]),
                           xytext=(5, 5), textcoords='offset points')
        
        ax.set_xlabel('Wavelength (nm)', fontsize=12)
        ax.set_ylabel('Refractive Index (n)', fontsize=12)
        ax.set_title(f'Dispersion Curve - {material_name}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def plot_angle_vs_refraction(incident_angles: np.ndarray,
                                refracted_angles: np.ndarray,
                                n1: float, n2: float,
                                save_path: str = None) -> plt.Figure:
        """
        Plot refraction angle vs incident angle
        
        Args:
            incident_angles: Incident angle array in degrees
            refracted_angles: Refracted angle array in degrees
            n1: First refractive index
            n2: Second refractive index
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Filter out invalid values (TIR)
        valid = ~np.isnan(refracted_angles)
        
        ax.plot(incident_angles[valid], refracted_angles[valid], 'b-', linewidth=2, label='Snell\'s Law')
        ax.plot(incident_angles, incident_angles, 'k--', alpha=0.5, label='No Refraction (n1=n2)')
        
        ax.set_xlabel('Incident Angle (degrees)', fontsize=12)
        ax.set_ylabel('Refracted Angle (degrees)', fontsize=12)
        ax.set_title(f'Refraction: n₁={n1:.3f} → n₂={n2:.3f}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(0, 90)
        ax.set_ylim(0, 90)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def plot_fresnel_coefficients(incident_angles: np.ndarray,
                                 fresnel_s: np.ndarray,
                                 fresnel_p: np.ndarray,
                                 fresnel_unpol: np.ndarray,
                                 save_path: str = None) -> plt.Figure:
        """
        Plot Fresnel reflection coefficients
        
        Args:
            incident_angles: Incident angle array in degrees
            fresnel_s: S-polarized reflection coefficients
            fresnel_p: P-polarized reflection coefficients
            fresnel_unpol: Unpolarized reflection coefficients
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(incident_angles, fresnel_s, 'b-', linewidth=2, label='S-polarized')
        ax.plot(incident_angles, fresnel_p, 'r-', linewidth=2, label='P-polarized')
        ax.plot(incident_angles, fresnel_unpol, 'g--', linewidth=2, label='Unpolarized')
        
        ax.set_xlabel('Incident Angle (degrees)', fontsize=12)
        ax.set_ylabel('Reflection Coefficient (R)', fontsize=12)
        ax.set_title('Fresnel Reflection Coefficients', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(0, 90)
        ax.set_ylim(0, 1)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def plot_focal_length_comparison(focal_lengths: Dict[float, float],
                                    labels: list = None,
                                    save_path: str = None) -> plt.Figure:
        """
        Plot focal length comparison across conditions
        
        Args:
            focal_lengths: Dictionary {condition: focal_length}
            labels: Labels for x-axis
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        conditions = list(focal_lengths.keys())
        values = list(focal_lengths.values())
        
        if not labels:
            labels = [str(c) for c in conditions]
        
        bars = ax.bar(range(len(conditions)), values, color='steelblue', edgecolor='black')
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}', ha='center', va='bottom')
        
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('Focal Length (mm)', fontsize=12)
        ax.set_title('Focal Length Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def plot_coating_transmission(wavelengths: np.ndarray,
                                 uncoated: np.ndarray,
                                 ar_coated: np.ndarray,
                                 mirror: np.ndarray,
                                 save_path: str = None) -> plt.Figure:
        """
        Compare transmission for different coatings
        
        Args:
            wavelengths: Wavelength array
            uncoated: Transmission for uncoated
            ar_coated: Transmission for AR coated
            mirror: Reflection for mirror coating
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(wavelengths, uncoated, 'k-', linewidth=2, label='Uncoated')
        ax.plot(wavelengths, ar_coated, 'g-', linewidth=2, label='Anti-Reflective')
        ax.plot(wavelengths, 1 - mirror, 'r--', linewidth=2, label='Mirror (1-R)')
        
        ax.fill_between(wavelengths, 0, uncoated, alpha=0.1, color='black')
        ax.fill_between(wavelengths, 0, ar_coated, alpha=0.1, color='green')
        
        ax.set_xlabel('Wavelength (nm)', fontsize=12)
        ax.set_ylabel('Transmission', fontsize=12)
        ax.set_title('Coating Effects on Transmission', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def plot_lens_2d_profile(lens_type: str, focal_length: float,
                            diameter: float = 25, thickness: float = 5,
                            save_path: str = None) -> plt.Figure:
        """
        Draw 2D lens profile
        
        Args:
            lens_type: Type of lens (biconvex, biconcave, etc.)
            focal_length: Focal length in mm
            diameter: Lens diameter
            thickness: Lens thickness
            save_path: Path to save figure
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        radius = diameter / 2
        
        # Calculate surface curvature
        # R = 2*f*(n-1) for symmetric biconvex
        n = 1.5  # Approximate
        R = 2 * focal_length * (n - 1) if focal_length > 0 else float('inf')
        
        # Draw lens based on type
        if lens_type == 'biconvex':
            # Two convex surfaces
            theta = np.linspace(-np.pi/2, np.pi/2, 100)
            if R != float('inf'):
                x_curve = np.sqrt(R**2 - (radius)**2) - np.sqrt(R**2 - (radius)**2)
                y_curve = radius * np.sin(theta)
            
            # Left surface
            arc1 = patches.Arc((0, 0), 2*R, 2*R, angle=0, theta1=-90+np.degrees(np.arcsin(radius/R)), 
                              theta2=90-np.degrees(np.arcsin(radius/R)), linewidth=2, color='blue')
            ax.add_patch(arc1)
            
            # Right surface
            arc2 = patches.Arc((thickness, 0), 2*R, 2*R, angle=0, theta1=90+np.degrees(np.arcsin(radius/R)),
                              theta2=270-np.degrees(np.arcsin(radius/R)), linewidth=2, color='blue')
            ax.add_patch(arc2)
        
        elif lens_type == 'biconcave':
            # Two concave surfaces
            arc1 = patches.Arc((-thickness/2, 0), 2*R, 2*R, angle=0, linewidth=2, color='blue')
            arc2 = patches.Arc((thickness/2, 0), 2*R, 2*R, angle=0, linewidth=2, color='blue')
            ax.add_patch(arc1)
            ax.add_patch(arc2)
        
        # Draw optical axis
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.axvline(x=0, color='k', linestyle='--', alpha=0.3)
        
        # Mark focal point
        if focal_length > 0:
            ax.plot([focal_length, focal_length], [-2, 2], 'r--', linewidth=1, alpha=0.5)
            ax.plot(focal_length, 0, 'ro', markersize=8, label=f'F ({focal_length:.1f}mm)')
        
        ax.set_xlim(-30, 40)
        ax.set_ylim(-20, 20)
        ax.set_aspect('equal')
        ax.set_xlabel('Distance (mm)', fontsize=12)
        ax.set_ylabel('Height (mm)', fontsize=12)
        ax.set_title(f'Lens Profile: {lens_type.replace("_", " ").title()}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def save_figure(fig: plt.Figure, filepath: str, dpi: int = 300):
        """
        Save matplotlib figure
        
        Args:
            fig: Matplotlib figure
            filepath: Output filepath
            dpi: DPI for saved image
        """
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
