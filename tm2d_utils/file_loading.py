from pathlib import Path

import mrcfile
import numpy as np
from Bio import PDB

import tm2d

_PARSERS = {".pdb": PDB.PDBParser, ".ent": PDB.PDBParser, ".cif": PDB.MMCIFParser, ".mmcif": PDB.MMCIFParser}


def load_density_from_mrc(file_path):
    """(density, pixel_size [A]) of a .mrc map: the first two arguments of tm2d.TemplateDensity.
    density: float32, indexed [z, y, x] as stored."""
    with mrcfile.open(file_path) as mrc:
        return mrc.data.astype(np.float32), float(mrc.voxel_size.x)


def load_atoms_from_pdb(file_path, remove_h: bool = True):
    """Atoms of the first model of a .pdb/.cif file for tm2d.TemplateAtomic: (coords, elements, bfactors).
    coords (N, 3) float32 [A], centered on the mean of the atom positions; elements: N upper-case symbols
    (deuterium as H); bfactors: N B factors [A^2] as in the file. Occupancies are not read.

    Elements come from Biopython: the PDB element column or the mmCIF type_symbol. When the PDB column is
    blank, Biopython guesses from the alignment of the atom name (" CA " is carbon, "CA  " calcium) and
    marks atoms it cannot place as "X". Any element without Peng factors raises."""
    file_path = Path(file_path)
    parser = _PARSERS.get(file_path.suffix.lower())
    if parser is None:
        raise ValueError(f"Unsupported structure file extension {file_path.suffix!r}; "
                         f"expected one of {sorted(_PARSERS)}")

    model = next(parser(QUIET=True).get_structure(file_path.stem, str(file_path)).get_models())
    atoms = list(model.get_atoms())
    elements = np.array([atom.element.upper() for atom in atoms])
    elements[elements == "D"] = "H"

    unknown = sorted(str(e) for e in set(elements) - tm2d.PENG_ELEMENTS)
    if unknown:
        examples = [atom.get_full_id() for atom, e in zip(atoms, elements) if e in unknown][:5]
        raise ValueError(f"{file_path.name}: no Peng factors for elements {unknown}; e.g. atoms {examples}")

    coords = np.array([atom.coord for atom in atoms], dtype=np.float32)
    bfactors = np.array([atom.bfactor for atom in atoms], dtype=np.float32)
    if remove_h:
        keep = elements != "H"
        coords, elements, bfactors = coords[keep], elements[keep], bfactors[keep]

    coords -= coords.mean(axis=0)
    return coords, elements, bfactors


def get_protein_radius(coords):
    """Largest distance [A] of an atom from the mean of the atom positions. coords (N, 3) [A] is not modified."""
    coords = np.asarray(coords, float)
    return np.linalg.norm(coords - coords.mean(axis=0), axis=1).max()
