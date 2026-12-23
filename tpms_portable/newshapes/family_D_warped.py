"""Family D: warped / deformed known lattices.

A known TPMS is evaluated at smoothly transformed coordinates (X', Y', Z') = W(X, Y, Z).
All warps are smooth (sin/cos, polynomials, smoothstep weights) and invertible for the amplitudes used.
Shapes D06..D10 are built around a duct axis at X = Y = 2*pi (the centre of the 2 x 2 preview block);
in the app that axis should be put on the duct centre line. They are not periodic in x and y.
Periodic coordinates (as found by screen.py):
    D01-D04 xyz | D05 x, y (period 2 cells in z) | D06 none | D07-D10 z only
"""
import numpy as np

from .lib import gyroid, schwarz_p, diamond, iwp, smoothstep

s, c = np.sin, np.cos
PI = np.pi
CX = CY = 2 * PI          # duct axis for D06..D10 (centre of a 2 x 2 cell block)


def _polar(X, Y):
    x, y = X - CX, Y - CY
    return x, y, x * x + y * y


def _rotate(X, Y, th):
    """Rotate the point (X, Y) about the duct axis by the angle th (may be an array)."""
    x, y = X - CX, Y - CY
    ct, st = c(th), s(th)
    return CX + ct * x - st * y, CY + st * x + ct * y


def _axis_blend(f_outer, X, Y, r0=2.2, dr=1.6):
    """Blend a polar-coordinate field (singular at the axis) into a smooth tube near the axis.
    cos(r) is an even function of r, so it is smooth at r = 0. Network form: open central channel.
    Sheet form: a round tube wall at r ~ 2.3 rad joined to the outer lattice."""
    _, _, r2 = _polar(X, Y)
    r = np.sqrt(r2)
    w = smoothstep((r - r0) / dr)                 # 0 near the axis, 1 for r > r0 + dr
    core = -0.6 * c(r) - 0.4
    return w * f_outer + (1 - w) * core


# ---------------------------------------------------------------- the 10 shapes
def sine_shear_gyroid(X, Y, Z):
    # each xy layer slides in x by a*sin(Z); dX'/dX = 1, so the map is always invertible
    return gyroid(X + 0.9 * s(Z), Y, Z)


def corkscrew_p(X, Y, Z):
    # each xy layer moves round a small circle as z grows: straight P channels become helices
    a = 0.8
    return schwarz_p(X + a * c(Z), Y + a * s(Z), Z)


def herringbone_iwp(X, Y, Z):
    # layers along z are shifted by an egg-crate wave in x and y (chevron pattern)
    return iwp(X, Y, Z + 0.8 * s(X) + 0.8 * s(Y))


def gyroid_warped_diamond(X, Y, Z):
    # diamond at coordinates pushed by two phase-shifted gyroid fields (domain warping)
    g = gyroid(X, Y, Z)
    h = gyroid(Y + 1.3, Z + 0.7, X + 2.1)
    return diamond(X + 0.35 * g, Y + 0.35 * h, Z)


def breathing_diamond(X, Y, Z):
    # cell length oscillates along z: Z' = Z + b*sin(Z/2), dZ'/dZ = 1 + b/2*cos(Z/2) >= 0.45 > 0
    return diamond(X, Y, Z + 1.1 * s(Z / 2))


def twisted_p(X, Y, Z):
    # Schwarz P twisted about the duct axis, angle = Z/16 (90 deg over 4 cells)
    Xr, Yr = _rotate(X, Y, Z / 16.0)
    return schwarz_p(Xr, Yr, Z)


def spiral_arm_gyroid(X, Y, Z):
    # static swirl: rotation angle grows with radius (0 at the axis, up to ~1 rad at the wall),
    # constant along z. Smooth at the axis because the angle depends on r^2
    _, _, r2 = _polar(X, Y)
    Xr, Yr = _rotate(X, Y, 1.2 * r2 / (r2 + 16.0))
    return gyroid(Xr, Yr, Z)


def radial_graded_iwp(X, Y, Z):
    # radial scaling k(r) = 1 + 0.25 r^2/40: cells about 2x finer at the block corners than at the axis
    x, y, r2 = _polar(X, Y)
    k = 1 + 0.25 * r2 / 40.0
    return iwp(CX + k * x, CY + k * y, Z)


def cylindrical_gyroid(X, Y, Z):
    # gyroid in cylindrical coordinates (r, 6*theta, z), blended to a smooth tube at the axis
    x, y, r2 = _polar(X, Y)
    return _axis_blend(gyroid(np.sqrt(r2), 6 * np.arctan2(y, x), Z), X, Y)


def logspiral_diamond(X, Y, Z):
    # diamond on a log-spiral (conformal) grid u = 6 ln r + 2 theta, v = 6 theta - 2 ln r;
    # integer 6 and 2 keep it continuous across theta = +-pi; in-plane cell size grows ~ r
    x, y, r2 = _polar(X, Y)
    lr = 0.5 * np.log(r2 + 1e-12)               # near the axis the weight is 0, so no blow-up
    th = np.arctan2(y, x)
    return _axis_blend(diamond(6 * lr + 2 * th, 6 * th - 2 * lr, Z), X, Y)


SHAPES = [
    dict(id="D01", name="Sine-sheared gyroid", f=sine_shear_gyroid,
         idea="Gyroid whose xy layers slide sideways by 0.9*sin(z): channels snake along the flow, which should "
              "break up straight streaks and raise mixing at a small pressure-drop cost; fully periodic."),
    dict(id="D02", name="Corkscrew Schwarz P", f=corkscrew_p,
         idea="Schwarz P with every xy layer moved round a small circle as z grows, so each straight P channel "
              "becomes a helix: adds swirl in every channel (secondary flow, heat transfer) and stays periodic."),
    dict(id="D03", name="Herringbone IWP", f=herringbone_iwp,
         idea="IWP with its layers staggered along z by an egg-crate wave sin(x)+sin(y), giving chevron-like walls "
              "like a herringbone mixer; may raise wall heat transfer and mixing; periodic in x, y, z."),
    dict(id="D04", name="Gyroid-warped diamond", f=gyroid_warped_diamond,
         idea="Diamond evaluated at coordinates pushed by two shifted gyroid fields (domain warping), giving an "
              "irregular, less directional diamond that keeps periodicity; a 'disordered' look for MRI phantoms."),
    dict(id="D05", name="Breathing diamond", f=breathing_diamond, cells=(2, 2, 4),
         idea="Diamond whose cell length alternates short / long along z (smooth, invertible z map): flow sees "
              "repeated contraction-expansion, a pulsing effect for mixing; cell-size grading is known in literature."),
    dict(id="D06", name="Twisted Schwarz P", f=twisted_p, cells=(2, 2, 4),
         idea="Schwarz P twisted about the duct axis (90 deg per 4 cells), so the straight channels wind round the "
              "centre: a built-in swirl generator; twisted TPMS appear in some papers; not periodic in x, y."),
    dict(id="D07", name="Spiral-arm gyroid", f=spiral_arm_gyroid,
         idea="Gyroid rotated by an angle that grows with radius but not with z, so the cross-section shows "
              "spiral arms; could guide flow toward or away from the wall; smooth at the axis, periodic in z."),
    dict(id="D08", name="Radially graded IWP", f=radial_graded_iwp,
         idea="IWP with cells about 2x finer near the duct wall than at the centre (smooth radial map): more area "
              "where the wall heat flux is and a low-resistance core; graded TPMS are known in literature."),
    dict(id="D09", name="Cylindrical gyroid", f=cylindrical_gyroid,
         idea="Gyroid wrapped in cylindrical coordinates (r, 6 theta, z) so cells follow a round duct, blended "
              "into a smooth central tube; conformal/cylindrical TPMS are known in literature; periodic in z."),
    dict(id="D10", name="Log-spiral diamond", f=logspiral_diamond,
         idea="Diamond on a conformal log-spiral grid, so cells grow with radius and the walls form spiral vanes "
              "like a swirler; central smooth tube at the axis; new as far as I know; periodic in z."),
]
