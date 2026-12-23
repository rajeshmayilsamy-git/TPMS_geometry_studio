"""Family E: topological / smooth boolean combinations of TPMS fields.

Sheet form: solid where |f| < t.  Network form: solid where f > c.
All blends use smin / smax (polynomial, k = 0.25 to 0.5 in unit() field units) or sqrt(a^2 + e^2)
as a smooth |a|, so every f is smooth and finite.
"""
import numpy as np
from .lib import gyroid, schwarz_p, diamond, unit, smin, smax, s, c, PI

uG = unit(gyroid)
uP = unit(schwarz_p)
uD = unit(diamond)


def sabs(a, e=0.15):
    """Smooth |a| (no kink at 0)."""
    return np.sqrt(a * a + e * e)


def union_gd(X, Y, Z):
    return smax(uG(X, Y, Z), uD(X, Y, Z), 0.4)


def f01(X, Y, Z):   # gyroid frame + diamond frame, smoothly fused
    return union_gd(X, Y, Z)


def f02(X, Y, Z):   # diamond network carved by the gyroid network
    return smin(uD(X, Y, Z), 0.8 - uG(X, Y, Z), 0.3)


def f03(X, Y, Z):   # smooth intersection gyroid and (shifted) Schwarz P
    return smin(uG(X, Y, Z), uP(X, Y, Z) + 0.6, 0.4)


def f04(X, Y, Z):   # two nested gyroid sheets (G = +-a) tied by axial spacer columns
    return -((sabs(uG(X, Y, Z)) - 0.55) + 0.45 * (c(X) + c(Y) - 1.0))


def f05(X, Y, Z):   # gyroid sheet with holes punched where Schwarz P is high
    return smax(sabs(uG(X, Y, Z)), 0.9 * uP(X, Y, Z) - 0.9, 0.3)


def f06(X, Y, Z):   # gyroid sheet + interrupted axial fins (strips at x = 0, pi around y = pi)
    return smin(sabs(uG(X, Y, Z)), sabs(1.3 * s(X)) + 0.35 + 0.35 * c(Y), 0.25)


def f07(X, Y, Z):   # gyroid network fused with a copy shifted a quarter cell along z
    return smax(uG(X, Y, Z), uG(X, Y, Z + PI / 2), 0.5)


def f08(X, Y, Z):   # hollow struts of the gyroid+diamond frame: solid shell 0.6 < U < 1.4
    U = union_gd(X, Y, Z)
    return (U - 0.6) * (1.4 - U)


def f09(X, Y, Z):   # diamond sheet threaded by gyroid network struts
    return smin(sabs(uD(X, Y, Z)), 1.3 - uG(X, Y, Z), 0.3)


def f10(X, Y, Z):   # diamond network with bulbous node fillets (+ at its nodes, - at the other net's nodes)
    return uD(X, Y, Z) + 1.2 * s(2 * X) * s(2 * Y) * s(2 * Z)


SHAPES = [
    dict(id="E01", name="Gyroid-diamond fused frames", f=f01,
         idea="Smooth union (smax) of the gyroid and diamond networks: two interpenetrating frames fused into one "
              "stiffer, more isotropic strut lattice with more strut crossings for flow splitting and mixing."),
    dict(id="E02", name="Diamond carved by gyroid", f=f02,
         idea="Smooth subtraction: the diamond network with the gyroid network core cut away, giving forked struts "
              "and extra side windows, so more open cross-flow and wetted area than plain diamond."),
    dict(id="E03", name="Gyroid-P intersection", f=f03,
         idea="Smooth intersection (smin) of the gyroid network and an offset Schwarz P field: gyroid struts trimmed "
              "into rounded beads, wide channels and low pressure drop with rounded overhangs for printing."),
    dict(id="E04", name="Double gyroid sheet, spacers", f=f04,
         idea="Two nested gyroid sheets (level +a and -a) joined by axial spacer columns: a double-wall sandwich with "
              "a third middle channel, for three-stream heat exchange or a stiff light MRI phantom wall."),
    dict(id="E05", name="Gyroid sheet with P holes", f=f05,
         idea="Gyroid sheet perforated where a Schwarz P field is high: the windows connect the two gyroid "
              "labyrinths so the fluids mix (one fluid domain) at lower pressure drop and less material."),
    dict(id="E06", name="Gyroid sheet + axial fins", f=f06,
         idea="Gyroid sheet smoothly joined to interrupted flat fins running along z: the fins straighten the flow "
              "and add area for heat transfer while the gaps keep cross flow and the gyroid keeps mixing."),
    dict(id="E07", name="Phase-shifted twin gyroid", f=f07,
         idea="Gyroid network fused with a copy shifted a quarter cell along the flow axis: thicker staggered "
              "strut pairs that break the gyroid's straight sight lines, more mixing, still periodic."),
    dict(id="E08", name="Hollow fused frame (2-fluid)", f=f08,
         idea="Network form is the shell between two levels of the gyroid+diamond union: hollow tubular struts, "
              "fluid inside the tubes and outside stays separate, a two-fluid tube-lattice heat exchanger."),
    dict(id="E09", name="Diamond sheet + gyroid struts", f=f09,
         idea="Diamond sheet with gyroid network struts threaded through both labyrinths: the struts brace the "
              "thin sheet and trip the flow, sheet-plus-strut hybrid for strength and turbulence."),
    dict(id="E10", name="Diamond net, filleted nodes", f=f10,
         idea="Diamond network plus a second-harmonic node field that swells its nodes and thins mid-struts: "
              "smooth node fillets lower stress peaks and print better, nodes act as flow splitters."),
]
