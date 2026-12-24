"""Family C: new trigonometric (Fourier) surfaces.

Not blends of the six known TPMS: new sums/products of sin and cos terms, mixed harmonics (2X, 2Z),
axis-dependent (anisotropic) forms that favour flow along z, and phase-modulated (wavy, helical) channels.
All are periodic in x, y and z with integer frequencies, smooth, and bounded (no division, no abs/min/max).
z is the flow axis.
"""
import numpy as np
from .lib import s, c


def _wavy_tubes(X, Y, Z, dx, dy, rung):
    """Square array of tubes along z whose axes follow (dx(Z), dy(Z)); 'rung' joins neighbour tubes."""
    U, V = X + dx, Y + dy
    return c(U) + c(V) + 0.6 * (1 - c(U) * c(V)) * rung


SHAPES = [
    dict(id="C01", name="Mixed-harmonic chiral (2:1)",
         idea="Cyclic chiral sum sin(2X)cos(Y)+sin(2Y)cos(Z)+sin(2Z)cos(X) mixing first and second harmonics; "
              "zero overlap with all six known shapes, about 1.6 times the surface area per volume of a "
              "gyroid sheet at the same cell size (good for heat transfer), with finer, more tortuous channels.",
         f=lambda X, Y, Z: s(2 * X) * c(Y) + s(2 * Y) * c(Z) + s(2 * Z) * c(X)),
    dict(id="C02", name="Z-doubled chiral (anisotropic)",
         idea="Gyroid-like chiral sum where only the z terms run at double frequency (sinX cosY + sinY cos2Z + "
              "sin2Z cosX): the walls corrugate twice per cell along the flow, so more wall contact and mixing "
              "along z than across, while both forms stay robust from 60 to 85 % porosity.",
         f=lambda X, Y, Z: s(X) * c(Y) + s(Y) * c(2 * Z) + s(2 * Z) * c(X)),
    dict(id="C03", name="Cubic product + 2nd harmonics",
         idea="cosX cosY cosZ minus 0.35 of the second harmonics (cos2X+cos2Y+cos2Z): a body-centred node "
              "lattice with rounded octahedral pores, a wider narrowest channel than IWP (3.5 vs 2.9 mm at "
              "10 mm cell) with more area; isotropic.",
         f=lambda X, Y, Z: c(X) * c(Y) * c(Z) - 0.35 * (c(2 * X) + c(2 * Y) + c(2 * Z))),
    dict(id="C04", name="Quarter-turn twist channels",
         idea="cosX cosZ + cosY sinZ + 0.5 cosX cosY: the walls face x at one z level and y a quarter cell "
              "later, giving wavy layers with offset windows; the flow must weave and turn through them "
              "(strong cross mixing, no straight path), robust in both forms.",
         f=lambda X, Y, Z: c(X) * c(Z) + c(Y) * s(Z) + 0.5 * c(X) * c(Y)),
    dict(id="C05", name="Perforated square ducts",
         idea="cosX cosY makes straight square ducts along z (low pressure drop, line of sight 43 %); the "
              "term 0.6 cos2Z sinX sinY punches staggered windows in the duct walls twice per cell, so "
              "neighbour channels exchange fluid (mixing) while the axial path stays straight.",
         f=lambda X, Y, Z: c(X) * c(Y) + 0.6 * c(2 * Z) * s(X) * s(Y)),
    dict(id="C06", name="Fourier woodpile",
         idea="cosY(1+cosZ)^2 + cosX(1-cosZ)^2: smooth layers of rods along x and along y alternating every half "
              "cell in z (the woodpile / log-pile known from photonic crystals, here as one smooth field): "
              "cross-flow over staggered rods for strong mixing and heat transfer, easy to print layer-wise.",
         f=lambda X, Y, Z: c(Y) * (1 + c(Z)) ** 2 + c(X) * (1 - c(Z)) ** 2),
    dict(id="C07", name="Helical tubes with rungs",
         idea="Square array of tubes along z whose axes follow a helix (phase X+1.5cosZ, Y+1.5sinZ), joined by "
              "perforated rung layers twice per cell: swirling axial channels (secondary flow, Dean-like mixing) with lower "
              "pressure drop than a gyroid; both forms pass.",
         f=lambda X, Y, Z: _wavy_tubes(X, Y, Z, 1.5 * c(Z), 1.5 * s(Z), c(2 * Z))),
    dict(id="C08", name="Serpentine tubes with rungs",
         idea="Same tube array but the axes swing side to side in x (phase X+1.5 sinZ), joined by "
              "perforated rung layers once per cell: wavy-channel flow that breaks up the boundary layer at each bend, between "
              "straight ducts and a gyroid in pressure drop.",
         f=lambda X, Y, Z: _wavy_tubes(X, Y, Z, 1.5 * s(Z), 0 * Z, c(Z))),
    dict(id="C09", name="Herringbone plates",
         idea="Plates parallel to z that wave sideways along the flow (sin(X+0.9cosZ)), tied together by "
              "bridges 1.1 sinY cos2Z: a smooth herringbone / chevron plate exchanger as a lattice, low "
              "resistance along z and none across in x (as a network it is 5 pieces, held only by the tube wall).",
         f=lambda X, Y, Z: s(X + 0.9 * c(Z)) + 1.1 * s(Y) * c(2 * Z)),
    dict(id="C10", name="Perforated egg-crate baffles",
         idea="cosZ + 1.5 cosX cosY + 0.4 cos2X cos2Y: egg-crate baffles across the flow, each with a "
              "checkerboard of holes offset from the next baffle, so the flow zig-zags through (jet "
              "impingement mixing, high heat transfer, higher pressure drop); a stiff, printable cross brace.",
         f=lambda X, Y, Z: c(Z) + 1.5 * c(X) * c(Y) + 0.4 * c(2 * X) * c(2 * Y)),
]
