"""Family A: point-wise blends of known TPMS fields.

Each field is normalised with unit() (rms = 1 over a cell) before blending, so the weights are fair.
Some blends are negated: the network form is "solid where f > c", and for blends the two sides of the
surface are no longer the same, so the sign picks the side that stays in one piece.
Similar weighted-sum "hybrid TPMS" exist in literature (mostly G-P and P-D mixes); the exact
combinations, shifts, rotations and two-scale versions here are our own picks.
"""
from .lib import gyroid, schwarz_p, diamond, neovius, iwp, lidinoid, unit, PI

G, P, D, N, W, L = (unit(f) for f in (gyroid, schwarz_p, diamond, neovius, iwp, lidinoid))
P2 = unit(lambda X, Y, Z: schwarz_p(2 * X, 2 * Y, 2 * Z))     # half-size P cell (still periodic in 2*pi)
G2 = unit(lambda X, Y, Z: gyroid(2 * X, 2 * Y, 2 * Z))        # half-size gyroid cell
GP = unit(lambda X, Y, Z: G(X, Y, Z) * P(X, Y, Z))           # gyroid modulated by P


def a01(X, Y, Z):
    return -(P(X, Y, Z) + 0.55 * D(X, Y, Z))


def a02(X, Y, Z):
    return -(W(X, Y, Z) + 0.55 * G(X, Y, Z))


def a03(X, Y, Z):
    return -(N(X, Y, Z) + 0.825 * W(X, Y, Z))


def a04(X, Y, Z):
    return G(X, Y, Z) + 0.7 * D(X + PI / 4, Y + PI / 4, Z + PI / 4)


def a05(X, Y, Z):
    return -(G(X, Y, Z) + 0.6 * GP(X, Y, Z))


def a06(X, Y, Z):
    return G(X, Y, Z) + 0.45 * P2(X, Y, Z)


def a07(X, Y, Z):
    return -(P(X, Y, Z) + 0.5 * G2(X, Y, Z))


def a08(X, Y, Z):
    return G(X, Y, Z) + 0.6 * P(X, Y, 2 * Z)


def a09(X, Y, Z):
    return G(X, Y, Z) + 0.7 * G(-X, Y, Z)


def a10(X, Y, Z):
    return G(X, Y, Z) + 0.6 * N(X, Y, Z) + 0.5 * L(X, Y, Z)


SHAPES = [
    dict(id="A01", name="P-diamond blend", f=a01,
         idea="Schwarz P with 0.55 diamond mixed in: P's big straight z channels get diamond-like side "
              "branches, so more cross-mixing than P at lower pressure drop than diamond "
              "(P-D hybrids are known in literature, mostly as spatial transitions)."),
    dict(id="A02", name="IWP-gyroid blend", f=a02,
         idea="IWP plus 0.55 gyroid breaks IWP's cubic mirror symmetry and adds a swirl, so the flow "
              "turns more often for better heat transfer while keeping IWP's high surface area."),
    dict(id="A03", name="Neovius-IWP blend", f=a03,
         idea="Neovius plus 0.8 IWP opens Neovius's small necks into wider windows, so a high-area "
              "lattice with wider openings (in the test tube the sheet form traps closed pockets)."),
    dict(id="A04", name="Gyroid + offset diamond", f=a04,
         idea="Gyroid plus a diamond shifted by an eighth of a cell along the body diagonal: the phase "
              "shift makes uneven, tilted channels that break the gyroid's regular helix for mixing."),
    dict(id="A05", name="Gyroid-P product mix", f=a05,
         idea="Gyroid modulated by Schwarz P (G + 0.6*G*P): channel width swells and shrinks in a P "
              "pattern, so periodic speed changes along each path that could trip mixing."),
    dict(id="A06", name="Gyroid + half-cell P", f=a06,
         idea="Two-scale surface: gyroid with a small Schwarz P at half the cell size added, which "
              "puts dimples on the walls (more area, near-wall turbulence) without changing the main paths."),
    dict(id="A07", name="P + half-cell gyroid", f=a07,
         idea="Two-scale surface the other way round: Schwarz P chambers with a fine gyroid ripple, so "
              "P's low pressure drop with textured walls for heat transfer."),
    dict(id="A08", name="Gyroid + z-squeezed P", f=a08,
         idea="Gyroid plus a P that repeats twice per cell along z only: an anisotropic blend whose "
              "walls bulge every half cell along the flow, like a built-in row of turbulators."),
    dict(id="A09", name="Chiral-pair gyroid", f=a09,
         idea="Gyroid plus 0.7 of its mirror image (x flipped): the two opposite swirls partly cancel, "
              "giving a less twisting lattice, which may cut swirl-driven pressure loss in a duct."),
    dict(id="A10", name="Gyroid-Neovius-lidinoid mix", f=a10,
         idea="Three-way blend: gyroid base, Neovius for extra area, lidinoid for higher-frequency "
              "detail; an irregular-looking but periodic lattice, closer to foam for the MRI phantom."),
]
