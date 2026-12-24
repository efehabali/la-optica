# Native calculation engine

- `physics_core.hpp`: header-only C++17 numerical optics implementation.
- `physics_bindings.cpp`: pybind11 boundary that converts Python/NumPy values
  to C++ inputs and returns numerical data to Python.

This directory performs calculations only. Plotly and Matplotlib remain in the
Python visualization modules and render the data returned by `_physics_core`.

Build from the repository root with:

```powershell
python setup.py build_ext --inplace
```
