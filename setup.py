from pathlib import Path

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext


ROOT = Path(__file__).parent
README = ROOT / "README.md"
REQUIREMENTS = ROOT / "requirements.txt"


def read_requirements():
    if not REQUIREMENTS.exists():
        return []
    return [
        line.strip()
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


setup(
    name="optical-lens-simulator",
    version="0.1.0",
    description="Interactive optical lens ray tracing and spot analysis simulator.",
    long_description=README.read_text(encoding="utf-8") if README.exists() else "",
    long_description_content_type="text/markdown",
    packages=["optical_lens_simulator"],
    python_requires=">=3.9",
    install_requires=read_requirements(),
    entry_points={
        "console_scripts": [
            "optical-lens-simulator=optical_lens_simulator.main:main",
        ],
    },
    include_package_data=True,
    ext_modules=[Pybind11Extension(
        "optical_lens_simulator._physics_core",
        ["optical_lens_simulator/native/physics_bindings.cpp"],
        cxx_std=17,
    )],
    cmdclass={"build_ext": build_ext},
)
