"""Vectorised geographic distance and embedding vector similarity functions (Section 5.1-5.2)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

EARTH_RADIUS_KM: float = 6371.0


def haversine_km(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike,
    lon2: ArrayLike,
) -> NDArray[np.float64]:
    """Compute great-circle Haversine distance in kilometres over NumPy arrays.

    Formula:
        d = 2R * arcsin(sqrt(sin^2(dphi/2) + cos(phi1) * cos(phi2) * sin^2(dlam/2)))

    Args:
        lat1: Origin latitude(s) in decimal degrees.
        lon1: Origin longitude(s) in decimal degrees.
        lat2: Destination latitude(s) in decimal degrees.
        lon2: Destination longitude(s) in decimal degrees.

    Returns:
        Float64 NumPy array of distances in kilometres.
    """
    phi1 = np.radians(np.asarray(lat1, dtype=np.float64))
    lam1 = np.radians(np.asarray(lon1, dtype=np.float64))
    phi2 = np.radians(np.asarray(lat2, dtype=np.float64))
    lam2 = np.radians(np.asarray(lon2, dtype=np.float64))

    dphi = phi2 - phi1
    dlam = lam2 - lam1

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * (np.sin(dlam / 2.0) ** 2)
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    result: NDArray[np.float64] = EARTH_RADIUS_KM * c
    return result


def l2_normalize(vectors: ArrayLike, eps: float = 1e-12) -> NDArray[np.float32]:
    """L2-normalise a 1D vector or 2D row-matrix so cosine similarity equals inner product.

    Args:
        vectors: 1D vector of shape ``(d,)`` or 2D matrix of shape ``(n, d)``.
        eps: Small floor preventing division by zero for zero-norm vectors.

    Returns:
        Float32 array of identical shape with unit L2 norm along the last axis.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, np.float32(1.0))
    normalized: NDArray[np.float32] = np.where(norms > eps, arr / safe_norms, np.float32(0.0))
    return normalized


def cosine_similarity(a: ArrayLike, b: ArrayLike, eps: float = 1e-12) -> NDArray[np.float64]:
    """Compute exact cosine similarity between pairs of vectors or matrices.

    Supports:
        - two 1D vectors ``(d,)`` and ``(d,)`` -> scalar 0D float64 array
        - query ``(d,)`` against matrix ``(n, d)`` -> shape ``(n,)``
        - matrix ``(m, d)`` against matrix ``(n, d)`` -> shape ``(m, n)``

    Args:
        a: First vector or row matrix.
        b: Second vector or row matrix.
        eps: Numerical stability floor for norms.

    Returns:
        Cosine similarity array in ``[-1.0, 1.0]``.
    """
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)

    if va.ndim == 1 and vb.ndim == 1:
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        val = float(np.dot(va, vb) / denom) if denom > eps else 0.0
        return np.asarray(val, dtype=np.float64)

    va_2d = np.atleast_2d(va)
    vb_2d = np.atleast_2d(vb)
    norm_a = np.linalg.norm(va_2d, axis=1, keepdims=True)
    norm_b = np.linalg.norm(vb_2d, axis=1, keepdims=True)
    denom_mat: NDArray[Any] = norm_a @ norm_b.T
    dots: NDArray[Any] = va_2d @ vb_2d.T
    sim: NDArray[np.float64] = np.where(denom_mat > eps, dots / np.maximum(denom_mat, eps), 0.0)
    if va.ndim == 1:
        return np.asarray(sim[0], dtype=np.float64)
    if vb.ndim == 1:
        return np.asarray(sim[:, 0], dtype=np.float64)
    return sim
