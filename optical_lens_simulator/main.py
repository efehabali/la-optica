"""
Main entry point for Optical Lens Simulator
Choose between CLI or Streamlit web interface
"""

import sys
import argparse
import subprocess
from pathlib import Path

from optical_lens_simulator import __version__


PACKAGE_DIR = Path(__file__).resolve().parent


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Optical Lens Simulator - Interactive optics simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m optical_lens_simulator.main --cli    Run CLI interface
  python -m optical_lens_simulator.main --web    Run Streamlit web interface
  python -m optical_lens_simulator.main          Start Streamlit web interface
        """
    )
    
    parser.add_argument(
        '--cli',
        action='store_true',
        help='Start interactive CLI designer'
    )
    
    parser.add_argument(
        '--web',
        action='store_true',
        help='Start Streamlit web interface'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version=f'Optical Lens Simulator v{__version__}'
    )
    
    args = parser.parse_args()
    
    if args.cli:
        print("Starting CLI Interface...\n")
        try:
            from optical_lens_simulator.cli_designer import main as cli_main
        except ImportError:  # pragma: no cover
            from cli_designer import main as cli_main
        cli_main()
    
    elif args.web:
        print("Starting Streamlit Web Interface...\n")
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', str(PACKAGE_DIR / 'app_streamlit.py')])
    
    else:
        print("Starting Streamlit Web Interface...\n")
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', str(PACKAGE_DIR / 'app_streamlit.py')])


if __name__ == "__main__":
    main()
