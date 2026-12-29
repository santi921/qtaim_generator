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

    Returns (q float64 (n_atoms,), z int64 (n_atoms,)); q is NaN and z is 0 for an
    atom the record does not list. Z is the full nuclear charge: the stored
    populations include the core density added back for ECP atoms.
    """
    q = np.full(n_atoms, np.nan, dtype=np.float64)
    z = np.zeros(n_atoms, dtype=np.int64)
    block = (dict_fuzzy or {}).get(RAW_BECKE_FUZZY_KEY) or {}
    for key, pop in block.items():
        idx = _atom_index(key)
        if idx is None or not 0 <= idx < n_atoms:
            continue
        z[idx] = Element(key.split("_", 1)[1].capitalize()).Z
        q[idx] = z[idx] - float(pop)
    return q, z


def attach_vector_labels(graph, vectors: np.ndarray, charge: int, spin: int) -> None:
    """Put the vector labels on the atom store and the raw net charge / multiplicity on
    the global store (plain attributes, not features)."""
    graph["atom"].vec_labels = torch.as_tensor(vectors, dtype=torch.float32)
    graph["global"].net_charge = torch.tensor([int(charge)], dtype=torch.long)
    graph["global"].spin_multiplicity = torch.tensor([int(spin)], dtype=torch.long)
