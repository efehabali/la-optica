"""
CLI Designer module
Interactive command-line interface for lens design and simulation
"""

import os
import sys
import json
from typing import Dict, Optional
import numpy as np
try:
    from optical_lens_simulator.config import (
        LENS_TYPES, MATERIALS, MEDIUMS, COATINGS, LIGHT_COLORS,
        POLARIZATION_TYPES, validate_diopter, validate_wavelength,
        validate_angle, validate_intensity, validate_ray_count, validate_beam_width
    )
    from optical_lens_simulator.simulation import OpticalSimulation, SimulationInput
    from optical_lens_simulator.io_utils import IOUtils
    from optical_lens_simulator.visualization_2d import Visualization2D
except ImportError:  # pragma: no cover - direct script fallback
    from config import (
        LENS_TYPES, MATERIALS, MEDIUMS, COATINGS, LIGHT_COLORS,
        POLARIZATION_TYPES, validate_diopter, validate_wavelength,
        validate_angle, validate_intensity, validate_ray_count, validate_beam_width
    )
    from simulation import OpticalSimulation, SimulationInput
    from io_utils import IOUtils
    from visualization_2d import Visualization2D
import matplotlib.pyplot as plt


class CLIDesigner:
    """Interactive CLI for lens design"""
    
    def __init__(self):
        """Initialize CLI designer"""
        self.current_design = None
        self.simulation_results = None
    
    def start(self):
        """Start interactive CLI session"""
        print("\n" + "="*60)
        print("OPTICAL LENS SIMULATOR - Interactive CLI Mode".center(60))
        print("="*60)
        print()
        
        while True:
            print("\n" + "-"*60)
            print("MAIN MENU")
            print("-"*60)
            print("1. Design New Lens")
            print("2. Run Simulation")
            print("3. View Results")
            print("4. Save Design")
            print("5. Load Design")
            print("6. Export Results")
            print("7. Generate Report")
            print("0. Exit")
            print("-"*60)
            
            choice = input("Select option (0-7): ").strip()
            
            if choice == '1':
                self.current_design = self.design_lens_interactive()
            elif choice == '2':
                if self.current_design:
                    self.simulation_results = self.run_simulation()
                else:
                    print("❌ No lens design loaded. Please design a lens first.")
            elif choice == '3':
                if self.simulation_results:
                    self.display_results()
                else:
                    print("❌ No simulation results available.")
            elif choice == '4':
                if self.current_design:
                    self.save_design()
                else:
                    print("❌ No design to save.")
            elif choice == '5':
                self.load_design()
            elif choice == '6':
                if self.simulation_results:
                    self.export_results()
                else:
                    print("❌ No results to export.")
            elif choice == '7':
                if self.simulation_results:
                    self.generate_report()
                else:
                    print("❌ No results available.")
            elif choice == '0':
                print("\nGoodbye! 👋")
                break
            else:
                print("❌ Invalid option. Please try again.")
    
    def design_lens_interactive(self) -> Dict:
        """Interactive lens design wizard"""
        print("\n" + "="*60)
        print("LENS DESIGN WIZARD".center(60))
        print("="*60 + "\n")
        
        design = {}
        
        # Step 1: Lens Type
        print("Step 1: Lens Type")
        print("-" * 40)
        for i, (lens_type, description) in enumerate(LENS_TYPES.items(), 1):
            print(f"{i}. {lens_type.replace('_', ' ').title()}: {description}")
        
        while True:
            choice = input(f"\nSelect lens type (1-{len(LENS_TYPES)}): ").strip()
            try:
                lens_types_list = list(LENS_TYPES.keys())
                selected_lens = lens_types_list[int(choice) - 1]
                design['lens_type'] = selected_lens
                print(f"✓ Selected: {selected_lens.replace('_', ' ').title()}")
                break
            except (ValueError, IndexError):
                print("❌ Invalid selection.")
        
        # Step 2: Lens Power
        print("\n\nStep 2: Lens Power (Diopter or Focal Length)")
        print("-" * 40)
        print("Option 1: Enter Diopter (D)")
        print("Option 2: Enter Focal Length (mm)")
        
        while True:
            power_choice = input("\nSelect (1 or 2): ").strip()
            if power_choice == '1':
                while True:
                    try:
                        diopter = float(input("Enter diopter value: ").strip())
                        if validate_diopter(diopter):
                            design['diopter'] = diopter
                            print(f"✓ Diopter: {diopter:.2f} D (Focal length: {1000/diopter:.2f} mm)")
                            break
                        else:
                            print("❌ Invalid diopter value. Must be non-zero.")
                    except ValueError:
                        print("❌ Please enter a valid number.")
                break
            elif power_choice == '2':
                while True:
                    try:
                        focal_length = float(input("Enter focal length (mm): ").strip())
                        if focal_length != 0:
                            design['diopter'] = 1000 / focal_length
                            print(f"✓ Focal Length: {focal_length:.2f} mm (Diopter: {1000/focal_length:.2f} D)")
                            break
                        else:
                            print("❌ Focal length cannot be zero.")
                    except ValueError:
                        print("❌ Please enter a valid number.")
                break
            else:
                print("❌ Invalid option.")
        
        # Step 3: Material
        print("\n\nStep 3: Lens Material")
        print("-" * 40)
        for i, (material, info) in enumerate(MATERIALS.items(), 1):
            print(f"{i}. {info['name']}: {info['description']}")
        print(f"{len(MATERIALS)+1}. Custom material")
        
        while True:
            choice = input(f"\nSelect material (1-{len(MATERIALS)+1}): ").strip()
            try:
                materials_list = list(MATERIALS.keys())
                if int(choice) <= len(MATERIALS):
                    design['material'] = materials_list[int(choice) - 1]
                    print(f"✓ Selected: {MATERIALS[design['material']]['name']}")
                    break
                else:
                    custom_n = float(input("Enter custom refractive index (n): "))
                    design['material'] = 'custom'
                    design['custom_index'] = custom_n
                    print(f"✓ Custom material with n={custom_n:.3f}")
                    break
            except (ValueError, IndexError):
                print("❌ Invalid selection.")
        
        # Step 4: Surrounding Medium
        print("\n\nStep 4: Surrounding Medium")
        print("-" * 40)
        for i, (medium, info) in enumerate(MEDIUMS.items(), 1):
            print(f"{i}. {info['name']}: {info['description']}")
        
        while True:
            choice = input(f"\nSelect medium (1-{len(MEDIUMS)}): ").strip()
            try:
                mediums_list = list(MEDIUMS.keys())
                design['medium'] = mediums_list[int(choice) - 1]
                print(f"✓ Selected: {MEDIUMS[design['medium']]['name']}")
                break
            except (ValueError, IndexError):
                print("❌ Invalid selection.")
        
        # Step 5: Coating
        print("\n\nStep 5: Lens Coating")
        print("-" * 40)
        for i, (coating, info) in enumerate(COATINGS.items(), 1):
            print(f"{i}. {info['name']}: {info['description']}")
        
        while True:
            choice = input(f"\nSelect coating (1-{len(COATINGS)}): ").strip()
            try:
                coatings_list = list(COATINGS.keys())
                design['coating'] = coatings_list[int(choice) - 1]
                print(f"✓ Selected: {COATINGS[design['coating']]['name']}")
                break
            except (ValueError, IndexError):
                print("❌ Invalid selection.")
        
        # Step 6: Light Properties
        print("\n\nStep 6: Incident Light Properties")
        print("-" * 40)
        
        # Wavelength/Color
        print("Light Source:")
        print("1. Select predefined color")
        print("2. Enter custom wavelength (nm)")
        
        while True:
            light_choice = input("\nSelect (1 or 2): ").strip()
            if light_choice == '1':
                for i, (color, data) in enumerate(LIGHT_COLORS.items(), 1):
                    print(f"{i}. {color.capitalize()}: {data['wavelength']} nm")
                
                while True:
                    color_choice = input(f"\nSelect color (1-{len(LIGHT_COLORS)}): ").strip()
                    try:
                        colors_list = list(LIGHT_COLORS.keys())
                        selected_color = colors_list[int(color_choice) - 1]
                        design['wavelength_nm'] = LIGHT_COLORS[selected_color]['wavelength']
                        print(f"✓ Selected: {selected_color.capitalize()} ({design['wavelength_nm']} nm)")
                        break
                    except (ValueError, IndexError):
                        print("❌ Invalid selection.")
                break
            elif light_choice == '2':
                while True:
                    try:
                        wavelength = float(input("Enter wavelength (nm, 300-1500): ").strip())
                        if validate_wavelength(wavelength):
                            design['wavelength_nm'] = wavelength
                            print(f"✓ Wavelength: {wavelength} nm")
                            break
                        else:
                            print("❌ Wavelength must be between 300-1500 nm.")
                    except ValueError:
                        print("❌ Please enter a valid number.")
                break
            else:
                print("❌ Invalid option.")
        
        # Incident Angle
        while True:
            try:
                angle = float(input("\nIncident angle (degrees, 0-90): ").strip())
                if validate_angle(angle):
                    design['incident_angle_deg'] = angle
                    print(f"✓ Incident angle: {angle}°")
                    break
                else:
                    print("❌ Angle must be between 0-90 degrees.")
            except ValueError:
                print("❌ Please enter a valid number.")
        
        # Ray count
        while True:
            try:
                ray_count = int(input("\nNumber of rays (1-1000): ").strip())
                if validate_ray_count(ray_count):
                    design['ray_count'] = ray_count
                    print(f"✓ Ray count: {ray_count}")
                    break
                else:
                    print("❌ Ray count must be between 1-1000.")
            except ValueError:
                print("❌ Please enter a valid integer.")
        
        # Beam width
        while True:
            try:
                beam_width = float(input("Beam width (mm, 0.1-50): ").strip())
                if validate_beam_width(beam_width):
                    design['beam_width_mm'] = beam_width
                    print(f"✓ Beam width: {beam_width} mm")
                    break
                else:
                    print("❌ Beam width must be between 0.1-50 mm.")
            except ValueError:
                print("❌ Please enter a valid number.")
        
        # Intensity
        while True:
            try:
                intensity = float(input("Light intensity (0-1): ").strip())
                if validate_intensity(intensity):
                    design['intensity'] = intensity
                    print(f"✓ Intensity: {intensity}")
                    break
                else:
                    print("❌ Intensity must be between 0-1.")
            except ValueError:
                print("❌ Please enter a valid number.")
        
        # Polarization
        print("\nPolarization:")
        for i, (pol, desc) in enumerate(POLARIZATION_TYPES.items(), 1):
            print(f"{i}. {desc}")
        
        while True:
            pol_choice = input(f"\nSelect (1-{len(POLARIZATION_TYPES)}): ").strip()
            try:
                pol_types = list(POLARIZATION_TYPES.keys())
                design['polarization'] = pol_types[int(pol_choice) - 1]
                print(f"✓ Selected: {POLARIZATION_TYPES[design['polarization']]}")
                break
            except (ValueError, IndexError):
                print("❌ Invalid selection.")
        
        print("\n✓ Lens design complete!\n")
        return design
    
    def run_simulation(self) -> Dict:
        """Run simulation with current design"""
        print("\nRunning simulation...")
        
        try:
            sim_input = SimulationInput(
                lens_type=self.current_design['lens_type'],
                diopter=self.current_design['diopter'],
                material=self.current_design['material'],
                medium=self.current_design['medium'],
                coating=self.current_design['coating'],
                wavelength_nm=self.current_design['wavelength_nm'],
                incident_angle_deg=self.current_design['incident_angle_deg'],
                ray_count=self.current_design['ray_count'],
                beam_width_mm=self.current_design['beam_width_mm'],
                intensity=self.current_design['intensity'],
                polarization=self.current_design['polarization']
            )
            
            simulation = OpticalSimulation(sim_input)
            results = simulation.run_simulation()
            
            print("✓ Simulation completed successfully!")
            return results
        
        except Exception as e:
            print(f"❌ Simulation failed: {str(e)}")
            return None
    
    def display_results(self):
        """Display simulation results"""
        print("\n" + "="*60)
        print("SIMULATION RESULTS".center(60))
        print("="*60 + "\n")
        
        # Lens Properties
        if 'lens_properties' in self.simulation_results:
            print("LENS PROPERTIES:")
            print("-" * 40)
            for key, value in self.simulation_results['lens_properties'].items():
                if isinstance(value, float):
                    print(f"{key:.<35} {value:.6f}")
                else:
                    print(f"{key:.<35} {value}")
        
        # Optical Properties
        print("\nOPTICAL PROPERTIES:")
        print("-" * 40)
        print(f"Refractive Index (Lens)........... {self.simulation_results.get('refractive_index_lens', 0):.6f}")
        print(f"Refractive Index (Medium)........ {self.simulation_results.get('refractive_index_medium', 0):.6f}")
        print(f"Critical Angle................... {self.simulation_results.get('critical_angle_deg', 0):.2f}°")
        print(f"Total Internal Reflection........ {self.simulation_results.get('total_internal_reflection', False)}")
        
        # Fresnel Coefficients
        fresnel = self.simulation_results.get('fresnel_coefficients', {})
        print("\nFRESNEL COEFFICIENTS:")
        print("-" * 40)
        print(f"Reflectance...................... {fresnel.get('reflectance', 0):.6f}")
        print(f"Transmittance.................... {fresnel.get('transmittance', 0):.6f}")
        print(f"Absorptance...................... {fresnel.get('absorptance', 0):.6f}")
    
    def save_design(self):
        """Save current design"""
        filename = input("\nEnter filename (without extension): ").strip()
        if filename:
            filepath = IOUtils.save_design_json(self.current_design, f"{filename}.json")
            print(f"✓ Design saved to: {filepath}")
    
    def load_design(self):
        """Load design from file"""
        filename = input("\nEnter filename to load: ").strip()
        try:
            filepath = f"saved_designs/{filename}"
            self.current_design = IOUtils.load_design_json(filepath)
            print(f"✓ Design loaded successfully!")
        except FileNotFoundError:
            print(f"❌ File not found: {filepath}")
        except Exception as e:
            print(f"❌ Error loading file: {str(e)}")
    
    def export_results(self):
        """Export simulation results"""
        print("\nExport Options:")
        print("1. CSV Report")
        print("2. JSON Results")
        print("3. Both")
        
        choice = input("\nSelect (1-3): ").strip()
        
        if choice in ['1', '3']:
            filepath = IOUtils.save_results_csv(self.simulation_results)
            print(f"✓ CSV saved to: {filepath}")
        
        if choice in ['2', '3']:
            filepath = IOUtils.save_design_json(self.simulation_results, "simulation_results.json")
            print(f"✓ JSON saved to: {filepath}")
    
    def generate_report(self):
        """Generate and display detailed report"""
        report = IOUtils.generate_report(self.simulation_results, self.current_design)
        print("\n" + report)
        
        # Option to save
        save_choice = input("\nSave report to file? (y/n): ").strip().lower()
        if save_choice == 'y':
            filename = input("Enter filename (without extension): ").strip()
            if filename:
                with open(f"results/{filename}.txt", 'w') as f:
                    f.write(report)
                print(f"✓ Report saved to: results/{filename}.txt")


def main():
    """Main entry point for CLI"""
    designer = CLIDesigner()
    designer.start()


if __name__ == "__main__":
    main()
