"""Aspheric lens surface helpers."""

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class AsphericCoefficients:
    radius_mm: float = 50.0
    conic_constant_k: float = 0.0
    A4: float = 0.0
    A6: float = 0.0
    A8: float = 0.0
    A10: float = 0.0

    @property
    def curvature(self) -> float:
        if not np.isfinite(self.radius_mm) or abs(self.radius_mm) < 1e-12:
            return 0.0
        return 1.0 / self.radius_mm


def aspheric_sag(r, radius_mm: float, conic_constant_k: float = 0.0,
                 A4: float = 0.0, A6: float = 0.0,
                 A8: float = 0.0, A10: float = 0.0):
    """Return even-asphere sag for radial coordinate r."""
    r = np.asarray(r, dtype=float)
    c = 0.0 if not np.isfinite(radius_mm) or abs(radius_mm) < 1e-12 else 1.0 / radius_mm
    under = 1.0 - (1.0 + conic_constant_k) * (c ** 2) * (r ** 2)
    under = np.maximum(under, 0.0)
    base = (c * r ** 2) / (1.0 + np.sqrt(under))
    return base + A4 * r ** 4 + A6 * r ** 6 + A8 * r ** 8 + A10 * r ** 10


def aspheric_sag_derivative(r, radius_mm: float, conic_constant_k: float = 0.0,
                            A4: float = 0.0, A6: float = 0.0,
                            A8: float = 0.0, A10: float = 0.0):
    """Numerical derivative dz/dr, robust for small educational models."""
    r = np.asarray(r, dtype=float)
    eps = np.maximum(1e-5, np.abs(r) * 1e-5)
    return (
        aspheric_sag(r + eps, radius_mm, conic_constant_k, A4, A6, A8, A10)
        - aspheric_sag(np.maximum(0.0, r - eps), radius_mm, conic_constant_k, A4, A6, A8, A10)
    ) / (eps + np.minimum(eps, r))


def coefficients_from_strength(strength: str) -> Dict[str, float]:
    """Beginner-friendly coefficient presets."""
    strength = (strength or "Medium").lower()
    if strength == "low":
        return {"k": -0.35, "A4": -1.0e-7, "A6": 1.0e-10, "A8": 0.0, "A10": 0.0}
    if strength == "high":
        return {"k": -1.20, "A4": -5.0e-7, "A6": 6.0e-10, "A8": -2.0e-13, "A10": 0.0}
    return {"k": -0.75, "A4": -2.5e-7, "A6": 2.5e-10, "A8": -8.0e-14, "A10": 0.0}

