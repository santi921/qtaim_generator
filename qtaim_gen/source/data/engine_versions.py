"""
One version number for the whole descriptor engine (charge, surface and QTAIM engines), and
per version the routines it added or whose stored values it changed. Every engine-produced
routine records the ENGINE_VERSION it ran at in the job's provenance.json
(utils/provenance.py); a stored routine is current when that version is at least the last
version that added or changed it.

Rules: a new routine goes in "added" under a new version; a change that alters a routine's
stored values goes in "changed". Versions 1-3 are the earlier charge/surface-engine stamps
(timings.json "_engine_versions", which moved together); the QTAIM engine predates the first
stamp and enters under version 1. The native wavefunction converter is not versioned here:
its provenance entry records the mode, and a converter change that alters wavefunctions is a
new mode (omol.NATIVE_CONVERT_MODES), which validation and the converter check compare.
Stamps only exist since 2026-11-03, so changes before that (converged MBIS as the default,
2026-10-15; planarity in the surface engine, 2026-11-02) carry no version of their own.
"""

from qtaim_gen.source.data.multiwfn import (
    ENGINE_LEVEL2_ROUTINES,
    ENGINE_ROUTINES,
    FUKUI_ROUTINES,
    MBIS_FAMILY,
    SURFACE_ENGINE_LEVEL2_ROUTINES,
    SURFACE_ENGINE_ROUTINES,
)

ENGINE_VERSION = 13

# the sub-engine that produces each engine routine: the "by" of its provenance entry
ROUTINE_ENGINE = {
    **{r: "charge_engine" for r in ENGINE_ROUTINES - SURFACE_ENGINE_ROUTINES},
    **{r: "surface_engine" for r in SURFACE_ENGINE_ROUTINES},
    "qtaim": "qtaim_engine",
    "ddec6": "ddec6",
}
ENGINES = frozenset(ROUTINE_ENGINE.values())

_V8 = frozenset({"ibsi_bond", "laplacian_bond"})
_V2 = (ENGINE_LEVEL2_ROUTINES - _V8) | {"elf_fuzzy"}
_V6 = frozenset({"chelpg"})
ENGINE_CHANGES = {
    1: {"added": frozenset(ROUTINE_ENGINE) - _V2 - SURFACE_ENGINE_LEVEL2_ROUTINES - _V6 - _V8 - FUKUI_ROUTINES - {"ddec6"},
        "changed": frozenset(),
        "note": "charge and surface engines, QTAIM engine (before version stamps)"},
    2: {"added": _V2, "changed": frozenset(),
        "note": "elf_fuzzy (full_set 1), gradient-norm and Laplacian fuzzy integrals (full_set 2)"},
    3: {"added": SURFACE_ENGINE_LEVEL2_ROUTINES, "changed": frozenset(),
        "note": "ESP surface (other_esp, full_set 2) in the surface engine"},
    4: {"added": frozenset(), "changed": frozenset(),
        "note": "one ENGINE_VERSION for all engines; provenance.json replaces the timings.json stamps"},
    5: {"added": frozenset(), "changed": frozenset(MBIS_FAMILY),
        "note": "MBIS fixed-point selection: objective over every atom, stalled check fits continue "
                "from their state, shell merging in the plain fallback, ties within 1e-8 relative "
                "go to a converged fit"},
    6: {"added": _V6, "changed": frozenset(),
        "note": "CHELPG (full_set 1) in the charge engine: Multiwfn's points, radii and fit, exact ESP"},
    7: {"added": frozenset({"ddec6"}), "changed": frozenset(),
        "note": "DDEC6 (core/ddec6.py, a port of Chargemol 09_26_2017), opt-in with --ddec6"},
    8: {"added": _V8, "changed": frozenset(),
        "note": "IBSI (full_set 1, IGMH on the 75 x 434 grid) and the Laplacian bond order (full_set 2, "
                "Multiwfn's 45 x 302 grid) in the charge engine"},
    9: {"added": frozenset(), "changed": frozenset({"ddec6"}),
        "note": "DDEC6 bond orders, overlap populations, SBOs and r^2-r^4 radial moments (Chargemol's "
                "bond order analysis) added to the ddec6 output"},
    10: {"added": FUKUI_ROUTINES, "changed": frozenset(),
         "note": "condensed Fukui functions (full_set 0): frontier-orbital and orbital-weighted f+ and f-, "
                 "Hirshfeld compositions on the main grid, spin-orbital convention, from the molden's "
                 "unoccupied orbitals"},
    11: {"added": frozenset(), "changed": frozenset(MBIS_FAMILY),
         "note": "MBIS fits end with a chord iteration (analytic Jacobian of the MBIS map) and stop when the "
                 "estimated distance to the fixed point is below 1e-8 e / 1e-8 relative, instead of the "
                 "per-step change (which left slow actinide fits up to 3.3e-5 e short); the fuzzy refit "
                 "reuses the charge fit's Jacobian"},
    12: {"added": frozenset(), "changed": frozenset(MBIS_FAMILY),
         "note": "MBIS: the fuzzy refit's plain fallback stops (rule \"stalled\", counted as converged) when "
                 "the charges' extrapolated remaining move is below 1e-4 e; a check fit without fallback "
                 "whose objective is below the best converged fit at evaluation 200 is dropped (rule "
                 "\"dropped\"); a distance stop on a borrowed Jacobian needs a fresh-Jacobian step to "
                 "confirm it; a check fit borrows the default fit's Jacobian only when their shell "
                 "layouts match"},
    13: {"added": frozenset(), "changed": frozenset({"qtaim"}),
         "note": "QTAIM engine: a seed within 0.2 Bohr of an earlier kept seed is dropped before Newton "
                 "(was: only bitwise repeats); bond paths take RK2 steps of 0.10 Bohr from points 0.5 Bohr "
                 "or more from the BCP (0.03 closer, as before), at most 600 points (60 Bohr, as before)"},
}


def last_change(routine: str) -> int:
    """The last version that added or changed this routine (0 if no version did: not an
    engine routine)."""
    return max((v for v, c in ENGINE_CHANGES.items() if routine in c["added"] | c["changed"]), default=0)


def is_current(routine: str, version) -> bool:
    """True when an engine routine recorded at this version needs no recompute."""
    last = last_change(routine)
    return bool(last) and isinstance(version, int) and version >= last


def routines_at(version: int) -> frozenset:
    """The engine routines a run of this version computed (added at or before it)."""
    return frozenset().union(*(c["added"] for v, c in ENGINE_CHANGES.items() if v <= version))
