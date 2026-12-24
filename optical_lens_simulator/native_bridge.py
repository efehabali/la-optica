"""Single import boundary for the compiled C++ calculation engine.

The second import supports Streamlit's direct-file execution mode, where the
package directory itself is placed on ``sys.path``.
"""

try:
    from optical_lens_simulator import _physics_core as native
except ImportError:  # pragma: no cover - direct Streamlit execution
    import _physics_core as native


def backend_name() -> str:
    """Return the active calculation backend name."""
    return "cpp-pybind11"
