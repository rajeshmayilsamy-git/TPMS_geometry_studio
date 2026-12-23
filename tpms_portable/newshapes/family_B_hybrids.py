"""Family B: spatial hybrids. One lattice whose type changes with position, joined smoothly.

All blends use unit()-normalised fields and C-infinity tanh (sigmoid) weights, so f stays smooth.
Coordinates are cell radians (one cell = 0..2*pi). Zone layouts that depend on the duct use the
preview block: duct axis at x = y = 2*pi (centre of a 2 x 2 cross-section), flow along +z from Z = 0,
z-graded shapes put their joint at Z = 4*pi (middle of a 4-cell long block).

Periodicity (one cell = 2*pi) is noted per shape. "period 2 cells" means it repeats every 4*pi.
Similarity note: screen.py measures similarity in the first cell only. For z-graded shapes that cell is
still the pure inlet type, so the number there is ~1.0 by design; similarity over the whole preview
block is much lower (see the report).
"""
import numpy as np
from .lib import gyroid, schwarz_p, diamond, iwp, unit

s, c = np.sin, np.cos
PI = np.pi

uG, uP, uD, uW = unit(gyroid), unit(schwarz_p), unit(diamond), unit(iwp)
uD2 = unit(lambda X, Y, Z: diamond(2 * X, 2 * Y, 2 * Z))       # diamond at half the cell size

# -IWP scaled so its 75th percentile matches the gyroid's: the network solid of both zones then sits at
# the same level, which keeps the joint in one piece (plain IWP leaves loose bits at the joint).
_g = np.linspace(0, 2 * PI, 33)[:-1]
_A = np.meshgrid(_g, _g, _g, indexing="ij")
_KW = float(np.quantile(uG(*_A), 0.75) / np.quantile(-uW(*_A), 0.75))


def uWm(X, Y, Z):
    return -_KW * uW(X, Y, Z)


def sig(u):
    """Smooth 0 -> 1 switch (tanh based, C-infinity)."""
    return 0.5 + 0.5 * np.tanh(u)


def mix(a, b, w):
    return (1 - w) * a + w * b


CX = CY = 2 * PI        # duct axis = x-y centre of the 2 x 2 preview block


def r2(X, Y):
    """Squared distance from the duct axis, in half-cells squared (block side wall at 4, corner at 8)."""
    return ((X - CX) ** 2 + (Y - CY) ** 2) / PI ** 2


# ---------------------------------------------------------------------------------------- shapes
def f_grad_gd(X, Y, Z):
    """Gyroid at the inlet, diamond at the outlet; joint centred at z = 2 cells, about 1 cell wide."""
    return mix(uG(X, Y, Z), uD(X, Y, Z), sig((Z - 4 * PI) / 2.0))


def f_core_shell(X, Y, Z):
    """Gyroid core around the duct axis, diamond shell near the duct wall."""
    return mix(uG(X, Y, Z), uD(X, Y, Z), sig((r2(X, Y) - 2.2) / 0.8))


def f_layers(X, Y, Z):
    """1-cell layers alternating gyroid / Schwarz P along z. P is shifted half a cell (-P) so its network
    nodes sit on the layer joints at z = pi, 3*pi; unshifted P leaves the network in two pieces."""
    return mix(uG(X, Y, Z), -uP(X, Y, Z), sig(3.0 * c(Z / 2)))


def f_checker(X, Y, Z):
    """3D checkerboard of 1-cell blocks, gyroid and diamond alternating in x, y and z."""
    return mix(uG(X, Y, Z), uD(X, Y, Z), sig(4.0 * c(X / 2) * c(Y / 2) * c(Z / 2)))


def f_sandwich(X, Y, Z):
    """Schwarz P | diamond | Schwarz P along z (P at both ends, diamond in the middle 2 cells)."""
    w = sig((Z - 2 * PI) / 1.5) * sig((6 * PI - Z) / 1.5)
    return mix(uP(X, Y, Z), uD(X, Y, Z), w)


def f_grad_size(X, Y, Z):
    """Gyroid with 1-cell period at the inlet, diamond with half-cell period at the outlet."""
    return mix(uG(X, Y, Z), uD2(X, Y, Z), sig((Z - 4 * PI) / 2.0))


def f_sheet_net(X, Y, Z):
    """Solid = band |G - m| < h of gyroid values. m = 0 gives the sheet gyroid (inlet), m = 1.35 gives the
    one-sided network gyroid (outlet, band covers G > 0.85 up to the gyroid maximum 1.73). Use NETWORK form."""
    G = uG(X, Y, Z)
    w = sig((Z - 4 * PI) / 2.0)
    m, h = 1.35 * w, 0.445 + 0.055 * w
    return h * h - (G - m) ** 2


def f_twist(X, Y, Z):
    """Half of the duct gyroid, half diamond; the dividing plane through the axis turns 360 deg per 4 cells."""
    a = Z / 4.0 + 0.75 * PI
    u = ((X - CX) * c(a) + (Y - CY) * s(a)) / PI
    return mix(uG(X, Y, Z), uD(X, Y, Z), sig(u / 0.35))


def f_oblique(X, Y, Z):
    """Slabs tilted 45 deg in the x-z plane, alternating gyroid / diamond, each 1 cell thick (along x)."""
    return mix(uG(X, Y, Z), uD(X, Y, Z), sig(3.0 * s((X + Z) / 2)))


def f_islands(X, Y, Z):
    """Roughly spherical IWP (inverted) islands centred on every cell corner, in a gyroid matrix."""
    q = (1 + c(X)) * (1 + c(Y)) * (1 + c(Z)) / 8          # 1 at cell corners, 0 at face centres
    return mix(uG(X, Y, Z), uWm(X, Y, Z), sig((q - 0.25) / 0.1))


LIT = "Sigmoid-blended multi-morphology TPMS are known in literature (e.g. Yang et al. 2014, Al-Ketan et al. 2018); "

SHAPES = [
    dict(id="B01", name="Gyroid-to-diamond graded", f=f_grad_gd, cells=(2, 2, 4),
         idea=LIT + "gyroid at the inlet for low pressure drop turns into diamond downstream for more wall area "
              "and mixing where the flow is developed (periodic x, y; graded in z)."),
    dict(id="B02", name="Core-shell gyroid/diamond", f=f_core_shell, cells=(2, 2, 2),
         idea="Open gyroid in the duct core and tighter diamond near the wall, to fight wall channelling and "
              "push flow and heat to the wall region (periodic in z only; zones tied to the duct axis)."),
    dict(id="B03", name="Layered gyroid/Schwarz P", f=f_layers, cells=(2, 2, 4),
         idea="1-cell layers of gyroid and Schwarz P alternate along the flow, so straight P channels and "
              "twisting gyroid channels take turns and repeatedly break up the boundary layer "
              "(periodic x, y; z period 2 cells)."),
    dict(id="B04", name="Checkerboard gyroid/diamond", f=f_checker, cells=(2, 2, 4),
         idea="3D checkerboard of gyroid and diamond cells: neighbouring channels have different resistance, "
              "so the flow keeps crossing sideways between them, good for mixing and dispersion "
              "(periodic in x, y, z with period 2 cells)."),
    dict(id="B05", name="P-diamond-P sandwich", f=f_sandwich, cells=(2, 2, 4),
         idea="3-zone sandwich: open Schwarz P at inlet and outlet straightens the flow and joins smoothly to "
              "plain ducts, dense diamond in the middle does the heat transfer (periodic x, y; zoned in z)."),
    dict(id="B06", name="Gyroid to half-cell diamond", f=f_grad_size, cells=(2, 2, 4),
         idea="Type and cell size change together: coarse gyroid inlet grades into diamond with half the "
              "cell size, doubling surface area downstream as the fluid heats up (periodic x, y; graded in z)."),
    dict(id="B07", name="Sheet-to-network gyroid", f=f_sheet_net, cells=(2, 2, 4),
         idea="Network form: one solid that is a thin gyroid sheet at the inlet (two interleaved channels) and "
              "slides into a gyroid strut network at the outlet (one open channel), joining two flow streams "
              "into one; also a stiffness / porosity grade (periodic x, y; graded in z)."),
    dict(id="B08", name="Twisted-interface hybrid", f=f_twist, cells=(2, 2, 4),
         idea="Half the cross-section is gyroid and half diamond; the dividing plane rotates with z (one "
              "turn per 4 cells), so the low-resistance side spirals and drives a slow swirl for mixing "
              "(not periodic in x, y; z period 4 cells)."),
    dict(id="B09", name="Oblique-slab gyroid/diamond", f=f_oblique, cells=(2, 2, 4),
         idea="45 deg tilted slabs of gyroid and diamond: the resistance contrast is inclined to the flow, so "
              "fluid is pushed sideways across the duct at every slab, a passive cross-mixer "
              "(periodic y; x and z period 2 cells)."),
    dict(id="B10", name="IWP islands in gyroid", f=f_islands, cells=(2, 2, 2),
         idea="Inverted-IWP islands at every cell corner inside a gyroid matrix (IWP level-matched to the "
              "gyroid so the joint stays one piece); local flow pockets that act as mixing cells while "
              "keeping full periodicity, so it tiles like a normal TPMS (periodic x, y, z)."),
]
