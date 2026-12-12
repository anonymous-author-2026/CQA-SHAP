"""Colour palette of the figures and tables."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Color:
    name: str
    hex: str


# -- Primary -----------------------------------------------------------------
ULTRABLAU = Color("Ultrablau", "#0025aa")

# -- Secondary (may be tinted 100% -> 20%) -----------------------------------
HIMMELBLAU = Color("Himmelblau", "#0a75c4")
SAPHIRBLAU = Color("Saphirblau", "#181c62")
IRISVIOLETT = Color("Irisviolett", "#7e3fa8")
FUCHSIAROT = Color("Fuchsiarot", "#c138a0")
MEERBLAU = Color("Meerblau", "#23a9c9")
ARKTISBLAU = Color("Arktisblau", "#50d1d1")

# -- Tertiary (accent only, never tinted, never a large fill) ---------------
LIMETTENGRUEN = Color("Limettengruen", "#acea3d")
GRANATPINK = Color("Granatpink", "#ef3a84")

HIMMELBLAU_TINTS = {
    100: "#0a75c4",
    80: "#3b91d0",
    60: "#6cacdc",
    40: "#9dc8e7",
    20: "#cee3f3",
}

# Neutral grays for surfaces/text.
INK = "#1c1e21"
INK_MUTED = "#5b5f66"
SURFACE = "#fcfcfb"
SURFACE_ALT = "#f1f3f8"
BORDER = "#dde1ea"
