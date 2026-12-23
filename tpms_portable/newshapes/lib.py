"""Shared building blocks for new lattice shapes.

A shape is a scalar field f(X, Y, Z) in cell coordinates: X = 2*pi*x/cell, so one cell is 0..2*pi.
Sheet form: solid where |f| < t.   Network form: solid where f > c.   (Same rule as the app.)
t and c are found from the wanted porosity, so the size of f does not matter, only its shape.
"""
import numpy as np

s, c = np.sin, np.cos
PI = np.pi


# ---- the six TPMS already in the app (same formulas as tpms_portable/core.py) ----
def gyroid(X, Y, Z):
    return s(X) * c(Y) + s(Y) * c(Z) + s(Z) * c(X)


def schwarz_p(X, Y, Z):
    return c(X) + c(Y) + c(Z)


def diamond(X, Y, Z):
    return s(X) * s(Y) * s(Z) + s(X) * c(Y) * c(Z) + c(X) * s(Y) * c(Z) + c(X) * c(Y) * s(Z)


def neovius(X, Y, Z):
    return (3 * (c(X) + c(Y) + c(Z)) + 4 * c(X) * c(Y) * c(Z)) / 4


def iwp(X, Y, Z):
    return (2 * (c(X) * c(Y) + c(Y) * c(Z) + c(Z) * c(X)) - (c(2 * X) + c(2 * Y) + c(2 * Z))) / 2


def lidinoid(X, Y, Z):
    T = s(2 * X) * c(Y) * s(Z) + s(2 * Y) * c(Z) * s(X) + s(2 * Z) * c(X) * s(Y)
    Q = c(2 * X) * c(2 * Y) + c(2 * Y) * c(2 * Z) + c(2 * Z) * c(2 * X)
    return 0.5 * T - 0.5 * Q + 0.15


KNOWN = dict(gyroid=gyroid, schwarz_p=schwarz_p, diamond=diamond, neovius=neovius, iwp=iwp, lidinoid=lidinoid)


# ---- tools ----
def unit(f):
    """Scale a field so its typical size is about 1 (rms over one cell), for fair blending."""
    g = np.linspace(0, 2 * PI, 33)[:-1]
    A = np.meshgrid(g, g, g, indexing="ij")
    r = float(np.sqrt(np.mean(f(*A) ** 2)))
    return lambda X, Y, Z: f(X, Y, Z) / r


def smoothstep(u):
    """0 for u <= 0, 1 for u >= 1, smooth in between (C1)."""
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def smin(a, b, k=0.3):
    """Smooth minimum (polynomial). k = blend width in field units."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k=0.3):
    return -smin(-a, -b, k)
