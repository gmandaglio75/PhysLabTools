"""Relativistic four-vector utilities for physanalysis.

Convention
----------
Four-vectors use the component order

    (E, px, py, pz)

and the metric signature (+, -, -, -). All functions accept a single
four-vector with shape (4,) or arrays with shape (..., 4).
"""

import numpy as np


def _as_four_vector(p):
    p = np.asarray(p, dtype=float)
    if p.shape[-1:] != (4,):
        raise ValueError("A four-vector must have shape (..., 4): (E, px, py, pz).")
    if not np.all(np.isfinite(p)):
        raise ValueError("Four-vector components must be finite.")
    return p


def spatial(p):
    """Return the spatial part (px, py, pz) of a four-vector."""
    p = _as_four_vector(p)
    return p[..., 1:]


def momentum2(p):
    """Return |p|^2 = px^2 + py^2 + pz^2."""
    v = spatial(p)
    return np.sum(v * v, axis=-1)


def momentum(p):
    """Return the magnitude of the three-momentum |p|."""
    return np.sqrt(momentum2(p))


def minkowski_dot(p, q):
    """Minkowski scalar product p.q with metric (+,-,-,-)."""
    p = _as_four_vector(p)
    q = _as_four_vector(q)
    return p[..., 0] * q[..., 0] - np.sum(p[..., 1:] * q[..., 1:], axis=-1)


def mass2(p):
    """Return invariant mass squared: m^2 = E^2 - |p|^2."""
    p = _as_four_vector(p)
    return minkowski_dot(p, p)


def mass(p, *, atol=1e-12):
    """Return invariant mass.

    Tiny negative m^2 values compatible with floating-point roundoff are
    clipped to zero. Significantly space-like vectors return NaN.
    """
    m2 = mass2(p)
    scale = np.maximum(np.asarray(_as_four_vector(p))[..., 0] ** 2, 1.0)
    tiny_negative = (m2 < 0.0) & (m2 >= -atol * scale)
    m2 = np.where(tiny_negative, 0.0, m2)
    return np.where(m2 >= 0.0, np.sqrt(np.maximum(m2, 0.0)), np.nan)


def beta(p):
    """Return velocity beta = p/E as an array with shape (..., 3)."""
    p = _as_four_vector(p)
    E = p[..., 0]
    if np.any(E == 0.0):
        raise ValueError("Cannot calculate beta for a four-vector with E = 0.")
    b = p[..., 1:] / E[..., np.newaxis]
    if np.any(np.sum(b * b, axis=-1) >= 1.0):
        raise ValueError("beta requires a time-like four-vector with |beta| < 1.")
    return b


def gamma(beta_vector):
    """Return Lorentz gamma for one or more three-velocities."""
    b = np.asarray(beta_vector, dtype=float)
    if b.shape[-1:] != (3,):
        raise ValueError("beta_vector must have shape (..., 3).")
    b2 = np.sum(b * b, axis=-1)
    if np.any(b2 >= 1.0):
        raise ValueError("Lorentz boost requires |beta| < 1.")
    return 1.0 / np.sqrt(1.0 - b2)


def boost(p, beta_vector):
    """Lorentz-boost four-vector(s) by velocity beta_vector.

    The convention is the active boost used to take a rest-frame vector
    (m, 0) to (gamma*m, gamma*m*beta). Thus boosting decay products by
    beta(parent) transforms them from the parent's rest frame to the lab.

    Parameters
    ----------
    p : array-like, shape (..., 4)
        Four-vector(s) in (E, px, py, pz) order.
    beta_vector : array-like, shape (3,) or broadcastable (..., 3)
        Boost velocity in units of c.

    Returns
    -------
    numpy.ndarray
        Boosted four-vector(s), shape (..., 4).
    """
    p = _as_four_vector(p)
    b = np.asarray(beta_vector, dtype=float)
    if b.shape[-1:] != (3,):
        raise ValueError("beta_vector must have shape (..., 3).")

    # Broadcast explicitly so vectorized event/particle arrays work naturally.
    p_sp, b = np.broadcast_arrays(p[..., 1:], b)
    E = np.broadcast_to(p[..., 0][..., np.newaxis], p_sp.shape[:-1] + (1,))[..., 0]

    b2 = np.sum(b * b, axis=-1)
    if np.any(b2 >= 1.0):
        raise ValueError("Lorentz boost requires |beta| < 1.")

    g = 1.0 / np.sqrt(1.0 - b2)
    bp = np.sum(b * p_sp, axis=-1)

    # (gamma-1)/beta^2 tends to 1/2 as beta -> 0.
    factor = np.zeros_like(b2)
    nonzero = b2 > 0.0
    factor[nonzero] = (g[nonzero] - 1.0) / b2[nonzero]

    E_prime = g * (E + bp)
    p_prime = p_sp + (factor * bp + g * E)[..., np.newaxis] * b

    return np.concatenate((E_prime[..., np.newaxis], p_prime), axis=-1)


def boost_to_rest(p, reference):
    """Boost four-vector(s) into the rest frame of reference."""
    return boost(p, -beta(reference))


def invariant_mass(*vectors, atol=1e-12):
    """Return the invariant mass of the sum of one or more four-vectors.

    Examples
    --------
    invariant_mass(p1)
    invariant_mass(p1, p2)
    invariant_mass(p1, p2, p3)
    """
    if not vectors:
        raise ValueError("At least one four-vector is required.")
    total = np.zeros_like(_as_four_vector(vectors[0]), dtype=float)
    for p in vectors:
        total = total + _as_four_vector(p)
    return mass(total, atol=atol)


def invariant_mass2(*vectors):
    """Return invariant mass squared of the sum of four-vectors."""
    if not vectors:
        raise ValueError("At least one four-vector is required.")
    total = np.zeros_like(_as_four_vector(vectors[0]), dtype=float)
    for p in vectors:
        total = total + _as_four_vector(p)
    return mass2(total)


def four_vector(E, px, py, pz):
    """Construct broadcast-compatible four-vector array(s) in (E,px,py,pz)."""
    E, px, py, pz = np.broadcast_arrays(E, px, py, pz)
    return np.stack((E, px, py, pz), axis=-1).astype(float, copy=False)


__all__ = [
    "four_vector",
    "spatial",
    "momentum2",
    "momentum",
    "minkowski_dot",
    "mass2",
    "mass",
    "beta",
    "gamma",
    "boost",
    "boost_to_rest",
    "invariant_mass",
    "invariant_mass2",
]


def pt(p):
    p=_as_four_vector(p); return np.hypot(p[...,1],p[...,2])
def phi(p):
    p=_as_four_vector(p); return np.arctan2(p[...,2],p[...,1])
def theta(p):
    p=_as_four_vector(p); return np.arctan2(pt(p),p[...,3])
def eta(p):
    th=theta(p); return -np.log(np.tan(th/2))
def rapidity(p):
    p=_as_four_vector(p); return 0.5*np.log((p[...,0]+p[...,3])/(p[...,0]-p[...,3]))
def delta_phi(p,q):
    d=phi(p)-phi(q); return (d+np.pi)%(2*np.pi)-np.pi
def delta_r(p,q): return np.sqrt((eta(p)-eta(q))**2+delta_phi(p,q)**2)
def transverse_mass(p,q):
    return np.sqrt(np.maximum(0,2*pt(p)*pt(q)*(1-np.cos(delta_phi(p,q)))))

class LorentzVector:
    """Convenient immutable-style wrapper for one four-vector."""
    def __init__(self,E,px,py,pz): self.array=four_vector(E,px,py,pz)
    @classmethod
    def from_array(cls,p):
        p=_as_four_vector(p)
        if p.shape!=(4,): raise ValueError("LorentzVector represents one vector.")
        return cls(*p)
    @property
    def E(self): return float(self.array[0])
    @property
    def px(self): return float(self.array[1])
    @property
    def py(self): return float(self.array[2])
    @property
    def pz(self): return float(self.array[3])
    @property
    def p(self): return float(momentum(self.array))
    @property
    def pt(self): return float(pt(self.array))
    @property
    def mass(self): return float(mass(self.array))
    @property
    def theta(self): return float(theta(self.array))
    @property
    def phi(self): return float(phi(self.array))
    @property
    def eta(self): return float(eta(self.array))
    @property
    def rapidity(self): return float(rapidity(self.array))
    @property
    def beta(self): return beta(self.array)
    @property
    def gamma(self): return float(gamma(self.beta))
    def boost(self,b): return LorentzVector.from_array(boost(self.array,b))
    def __add__(self,other): return LorentzVector.from_array(self.array+other.array)
    def __sub__(self,other): return LorentzVector.from_array(self.array-other.array)
    def __array__(self,dtype=None): return np.asarray(self.array,dtype=dtype)
    def __repr__(self): return f"LorentzVector(E={self.E:g}, px={self.px:g}, py={self.py:g}, pz={self.pz:g})"

__all__ += ["pt","phi","theta","eta","rapidity","delta_phi","delta_r","transverse_mass","LorentzVector"]
