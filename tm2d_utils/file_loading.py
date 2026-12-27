import os
import warnings
from pathlib import Path

import mrcfile
import numpy as np
from Bio import PDB
from Bio.PDB.PDBExceptions import PDBConstructionWarning

import tm2d

_WATER_NAMES = {"HOH", "WAT", "H2O", "DOD", "D2O", "SOL", "TIP", "TIP3", "SPC"}
_PARSERS = {".pdb": PDB.PDBParser, ".ent": PDB.PDBParser, ".cif": PDB.MMCIFParser, ".mmcif": PDB.MMCIFParser}


def load_density_from_mrc(file_path):
    """(density, pixel_size [A]) of a .mrc map: the first two arguments of tm2d.TemplateDensity.
    density: float32, indexed [z, y, x] as stored."""
    with mrcfile.open(file_path) as mrc:
        return mrc.data.astype(np.float32), float(mrc.voxel_size.x)


def load_atoms_from_pdb(file_path, remove_h: bool = True, remove_waters: bool = False):
    """Atoms of the first model of a .pdb/.cif file for tm2d.TemplateAtomic: (coords, elements, bfactors).
    coords (N, 3) float32 [A], centered on the mean of the kept atoms; elements: N upper-case symbols
    (deuterium as H); bfactors: N B factors [A^2] as in the file. Occupancies are not read.

    remove_h: drop hydrogen and deuterium atoms (default True).
    remove_waters: drop water molecules (default False): residues Biopython marks as water (hetero flag "W") or
      named HOH, WAT, H2O, DOD, D2O, SOL, TIP, TIP3 or SPC.
    
    With both defaults, a deposited model read from its original file gives one copy of the molecule:
    the first model, one location per atom site, with waters, without hydrogens.

    Elements come from Biopython: the PDB element column or the mmCIF type_symbol. When the PDB column is
    blank, Biopython guesses from the alignment of the atom name (" CA " is carbon, "CA  " calcium) and
    marks atoms it cannot place as "X". Any element without Peng factors raises.

    Biopython keeps one atom per id (chain, residue, atom name, alternate location): a record that repeats an id is
    skipped (.pdb; an mmCIF file raises instead). Such atoms are lost, and a UserWarning gives their number and the
    first one. Alternate locations are not lost atoms: one location per site is kept, the one of highest occupancy."""
    file_path = Path(file_path)
    parser = _PARSERS.get(file_path.suffix.lower())
    if parser is None:
        raise ValueError(f"Unsupported structure file extension {file_path.suffix!r}; "
                         f"expected one of {sorted(_PARSERS)}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        structure = parser(QUIET=False).get_structure(file_path.stem, str(file_path))
    skipped = []
    for w in caught:
        if not issubclass(w.category, PDBConstructionWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        elif str(w.message).startswith("PDBConstructionException"):   # a record Biopython could not place
            skipped.append(str(w.message).split("\n")[0].removeprefix("PDBConstructionException: "))
    if skipped:
        warnings.warn(f"{file_path.name}: Biopython skipped {len(skipped)} atom record(s), so those atoms are missing; "
                      f"each (chain, residue, atom name, alternate location) must be unique. First: {skipped[0]}",
                      stacklevel=2)
    model = next(structure.get_models())
    atoms = list(model.get_atoms())
    if remove_waters:
        atoms = [a for a in atoms
                 if not (a.get_parent().id[0] == "W" or a.get_parent().get_resname().strip().upper() in _WATER_NAMES)]
    elements = np.array([atom.element.upper() for atom in atoms])
    elements[elements == "D"] = "H"
    if remove_h:
        atoms = [a for a, e in zip(atoms, elements) if e != "H"]
        elements = elements[elements != "H"]

    unknown = sorted(str(e) for e in set(elements) - tm2d.PENG_ELEMENTS)
    if unknown:
        examples = [atom.get_full_id() for atom, e in zip(atoms, elements) if e in unknown][:5]
        raise ValueError(f"{file_path.name}: no Peng factors for elements {unknown}; e.g. atoms {examples}")

    coords = np.array([atom.coord for atom in atoms], dtype=np.float32)
    bfactors = np.array([atom.bfactor for atom in atoms], dtype=np.float32)
    coords -= coords.mean(axis=0)
    return coords, elements, bfactors


def get_protein_radius(coords):
    """Largest distance [A] of an atom from the mean of the atom positions. coords (N, 3) [A] is not modified."""
    coords = np.asarray(coords, float)
    return np.linalg.norm(coords - coords.mean(axis=0), axis=1).max()


def _jsonable(obj):
    """obj with dataclasses as dicts, NumPy arrays and scalars as lists and numbers, paths as strings."""
    import dataclasses
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(file_path, obj, indent=1):
    """Write obj as JSON: dicts, lists, numbers and strings, with dataclasses (such as tm2d.CTFParams, in tm2d's own
    units) as dicts, NumPy arrays and scalars as lists and numbers, and paths as strings. Read it with load_json."""
    import json
    with open(file_path, "w") as f:
        json.dump(_jsonable(obj), f, indent=indent)
        f.write("\n")


def load_json(file_path):
    """The contents of a JSON file (dicts, lists, numbers, strings)."""
    import json
    with open(file_path) as f:
        return json.load(f)


def provenance():
    """Where the code that produced a result came from: the folders of tm2d and tm2d-utils with their git commit
    (`git describe --tags --always --dirty`, when the folder is in a checkout; the version in an installed package's metadata
    need not belong to the imported tree), the vkdispatch version, Python, the host, the time and the command line."""
    import datetime
    import platform
    import subprocess
    import sys
    import tm2d_utils

    def where(module):
        folder = os.path.dirname(os.path.abspath(module.__file__))
        try:
            commit = subprocess.run(["git", "-C", folder, "describe", "--tags", "--always", "--dirty"], capture_output=True,
                                    text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            commit = ""
        return {"folder": folder, "commit": commit or None}

    try:
        import vkdispatch
        vk = getattr(vkdispatch, "__version__", None)
    except ImportError:
        vk = None
    return {"tm2d": where(tm2d), "tm2d_utils": where(tm2d_utils), "vkdispatch": vk,
            "python": platform.python_version(), "host": platform.node(),
            "time": datetime.datetime.now().isoformat(timespec="seconds"), "command": _command_line()}


def _command_line():
    """The command line as typed: python -m <module> ... for a module run with -m, else the arguments."""
    import sys
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    head = [f"python -m {spec.name}"] if spec is not None and spec.name else sys.argv[:1]
    return " ".join(head + sys.argv[1:])
