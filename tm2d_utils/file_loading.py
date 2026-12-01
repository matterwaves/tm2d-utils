import dataclasses
from pathlib import Path

import mrcfile
import numpy as np
from Bio import PDB


ATOMIC_NUMBERS = {
    "H": 1,
    "D": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "NA": 11,
    "MG": 12,
    "P": 15,
    "S": 16,
    "CL": 17,
    "K": 19,
    "CA": 20,
    "MN": 25,
    "FE": 26,
    "CO": 27,
    "NI": 28,
    "CU": 29,
    "ZN": 30,
    "SE": 34,
    "BR": 35,
    "I": 53,
    "AU": 79,
}


@dataclasses.dataclass
class DensityData:
    density: np.ndarray
    pixel_size: float


def load_density_from_mrc(file_path) -> DensityData:
    with mrcfile.open(file_path) as mrc:
        return DensityData(
            density=mrc.data.astype(np.complex64),
            pixel_size=mrc.voxel_size.x,
        )


def load_coords_from_npz(file_path, remove_h: bool = True) -> np.ndarray:
    atom_data = np.load(file_path)
    atom_coords: np.ndarray = atom_data["coords"].astype(np.float32)

    if remove_h:
        atom_proton_counts: np.ndarray = atom_data["proton_counts"].astype(np.float32)
        atom_coords = atom_coords[atom_proton_counts != 1]

    atom_coords -= np.sum(atom_coords, axis=0) / atom_coords.shape[0]

    return atom_coords


def guess_element(atom):
    element = atom.element.strip().upper()
    if element:
        return "H" if element == "D" else element

    # Older PDBs may not have a populated element column.
    name = atom.get_name().strip().upper().lstrip("0123456789")
    if len(name) >= 2 and name[:2] in ATOMIC_NUMBERS:
        return name[:2]
    if len(name) >= 1 and name[0] in ATOMIC_NUMBERS:
        return name[0]
    raise ValueError(f"Could not determine element for atom {atom}")


def read_structure(file_path):
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()
    if suffix == ".pdb":
        parser = PDB.PDBParser(QUIET=True)
    elif suffix in {".cif", ".mmcif"}:
        parser = PDB.MMCIFParser(QUIET=True)
    else:
        raise ValueError(f"Unsupported structure file extension {suffix!r}; expected .pdb, .cif, or .mmcif")

    structure = parser.get_structure(file_path.stem, str(file_path))
    model = next(structure.get_models())
    coords = []
    proton_counts = []
    for atom in model.get_atoms():
        element = guess_element(atom)
        if element not in ATOMIC_NUMBERS:
            raise ValueError(f"Unsupported element {element!r} for atom {atom}")
        coords.append(atom.get_coord())
        proton_counts.append(ATOMIC_NUMBERS[element])

    return np.asarray(coords, dtype=np.float32), np.asarray(proton_counts, dtype=np.int32)


def load_coords_from_pdb(file_path, remove_h: bool = True) -> np.ndarray:
    atom_coords, atom_proton_counts = read_structure(file_path)

    if remove_h:
        atom_coords = atom_coords[atom_proton_counts != 1]

    atom_coords -= np.sum(atom_coords, axis=0) / atom_coords.shape[0]

    return atom_coords


def load_atoms_from_pdb(file_path, remove_h: bool = True):
    """Atoms of the first model of a .pdb / .cif file for tm2d.TemplateAtomic: (coords, elements, bfactors).
    coords (N, 3) float32 [A], centered on their mean as load_coords_from_pdb does (same atoms, same order);
    elements: N upper-case symbols; bfactors: N B factors [A^2] as in the file. Occupancies are not read."""
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()
    if suffix == ".pdb":
        parser = PDB.PDBParser(QUIET=True)
    elif suffix in {".cif", ".mmcif"}:
        parser = PDB.MMCIFParser(QUIET=True)
    else:
        raise ValueError(f"Unsupported structure file extension {suffix!r}; expected .pdb, .cif, or .mmcif")

    model = next(parser.get_structure(file_path.stem, str(file_path)).get_models())
    atoms = list(model.get_atoms())
    elements = np.array([guess_element(atom) for atom in atoms])
    coords = np.array([atom.get_coord() for atom in atoms], dtype=np.float32)
    bfactors = np.array([atom.get_bfactor() for atom in atoms], dtype=np.float32)

    if remove_h:
        keep = elements != "H"
        coords, elements, bfactors = coords[keep], elements[keep], bfactors[keep]

    coords -= np.sum(coords, axis=0) / coords.shape[0]

    return coords, elements, bfactors
