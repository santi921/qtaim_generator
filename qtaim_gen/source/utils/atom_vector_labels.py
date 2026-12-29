"""Atom-level vector labels (atomic dipoles) and the raw Becke charge.

One source of truth for both ways of getting these onto a graph: a fresh
GeneralConverter build (``atom_vector_labels: true``; ``charge_becke_raw`` in
keys_data / keys_target) and the patch of existing graph LMDBs
(scripts/helpers/patch_atom_vector_labels.py).

Vector labels live on ``graph["atom"].vec_labels``, float32 (n_atoms, n_targets, 3),
in the units of charge.lmdb (a.u., e*Bohr), unscaled, NaN where the record has
no value. They are never standardized per component: that would break
rotational equivariance. Training divides each target by one scalar.

Pairing (checked against the stored monopole dipoles): the dipoles stored under
``adch`` are those of the Hirshfeld atoms and go with the Hirshfeld charges; the
dipoles under ``becke`` go with the raw Becke charge Z - becke_fuzzy_density, not
with the stored ``becke`` charge, which is ADC-corrected. The sum over atoms of
q * R + mu reproduces the molecular dipole.
"""

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from pymatgen.core.periodic_table import Element

# vector target name -> scheme key in charge.lmdb holding its "atomic_dipole" block
VECTOR_LABEL_SOURCES = {
    "atomic_dipole_hirshfeld": "adch",
    "atomic_dipole_becke": "becke",
}
VECTOR_LABEL_NAMES = list(VECTOR_LABEL_SOURCES)
VECTOR_LABEL_UNITS = "a.u. (e*Bohr)"

RAW_BECKE_NAME = "charge_becke_raw"
RAW_BECKE_FUZZY_KEY = "becke_fuzzy_density"
# inputs that would give the raw Becke charge away when it is a target
RAW_BECKE_LEAK_ATOM = "fuzzy_" + RAW_BECKE_FUZZY_KEY
RAW_BECKE_LEAK_GLOBAL = (RAW_BECKE_LEAK_ATOM + "_sum", RAW_BECKE_LEAK_ATOM + "_abs_sum")
# a graph whose raw Becke charges miss the net charge by more than this (e) has
# unusable populations: an ECP core that was not added back, or the 1e10 that
# the Multiwfn parser stores for an overflowed field
CHARGE_SUM_TOL = 0.05


def _atom_index(key: str) -> Optional[int]:
    """'12_Cl' -> 11; None for non-atom keys such as 'sum'."""
    try:
        return int(key.split("_")[0]) - 1
    except ValueError:
        return None


def atomic_dipole_vectors(
    dict_charge: Optional[Mapping], n_atoms: int, names: Sequence[str] = VECTOR_LABEL_NAMES
) -> np.ndarray:
    """(n_atoms, len(names), 3) float32 atomic dipoles; NaN where the record has none."""
    out = np.full((n_atoms, len(names), 3), np.nan, dtype=np.float32)
    if not dict_charge:
        return out
    for t, name in enumerate(names):
        block = (dict_charge.get(VECTOR_LABEL_SOURCES[name]) or {}).get("atomic_dipole") or {}
        for key, vec in block.items():
            idx = _atom_index(key)
            if idx is not None and 0 <= idx < n_atoms and len(vec) == 3:
                out[idx, t] = vec
    return out


def raw_becke_charges(dict_fuzzy: Optional[Mapping], n_atoms: int) -> Tuple[np.ndarray, np.ndarray]:
    """Raw Becke charge Z - population per atom, and the Z read from the record keys.

    Returns (q float64 (n_atoms,), z int64 (n_atoms,)); z is 0 for an atom the
    record does not list, and q is NaN for it and for an atom whose stored
    population is not a number (the Multiwfn parser stores None for a field it
    could not read). Z is the full nuclear charge: the stored populations include
    the core density added back for ECP atoms.
    """
    q = np.full(n_atoms, np.nan, dtype=np.float64)
    z = np.zeros(n_atoms, dtype=np.int64)
    block = (dict_fuzzy or {}).get(RAW_BECKE_FUZZY_KEY) or {}
    for key, pop in block.items():
        idx = _atom_index(key)
        if idx is None or not 0 <= idx < n_atoms:
            continue
        z[idx] = Element(key.split("_", 1)[1].capitalize()).Z
        try:
            q[idx] = z[idx] - float(pop)
        except (TypeError, ValueError):
            pass
    return q, z


def checked_raw_becke_charges(
    dict_fuzzy: Optional[Mapping], n_atoms: int, net_charge: float, tol: float = CHARGE_SUM_TOL
) -> Tuple[np.ndarray, np.ndarray, str, float]:
    """raw_becke_charges, kept only when the whole graph is usable.

    The charges of a graph are a label only if every atom has one and they add up
    to the net charge within tol; otherwise all of them are NaN, so that one bad
    population cannot reach a label or the train statistics. Returns
    (q, z, status, sum_error): status is "ok", "missing" (no population at all),
    "partial" (some atoms without one) or "sum_off"; sum_error is
    |sum of charges - net charge| before any masking, NaN unless every atom has
    a population.
    """
    q, z = raw_becke_charges(dict_fuzzy, n_atoms)
    finite = np.isfinite(q)
    sum_error = float("nan")
    if finite.all():
        sum_error = abs(float(q.sum()) - float(net_charge))
        status = "ok" if sum_error <= tol else "sum_off"
    else:
        status = "partial" if finite.any() else "missing"
    if status != "ok":
        q = np.full(n_atoms, np.nan, dtype=np.float64)
    return q, z, status, sum_error


def attach_vector_labels(graph, vectors: np.ndarray, charge: int, spin: int) -> None:
    """Put the vector labels on the atom store and the raw net charge / multiplicity on
    the global store (plain attributes, not features)."""
    graph["atom"].vec_labels = torch.as_tensor(vectors, dtype=torch.float32)
    graph["global"].net_charge = torch.tensor([int(charge)], dtype=torch.long)
    graph["global"].spin_multiplicity = torch.tensor([int(spin)], dtype=torch.long)
