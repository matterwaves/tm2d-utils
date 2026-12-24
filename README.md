# tm2d-utils

`tm2d-utils` holds the helper code that goes with [`tm2d`](https://github.com/sharhar/tm2d), a package for 2D template matching in cryo-EM. `tm2d` contains the core algorithms (more information: [arXiv:2612.21127 [eess.SP]](https://arxiv.org/abs/2612.21127)). This package adds what surrounds a search:

- loading atomic models (PDB, mmCIF) and maps (MRC), RELION star files, and particle stacks from RELION jobs (`ParticleStack`);
- converting RELION's CTF, pose and position conventions to tm2d's and back (`tm2d_utils.relion`);
- preparing images (normalization, downsampling, and filtering) and whitening weights for tm2d's comparator;
- CTF presets, orientation sampling, and symmetry-aware orientation errors;
- detection statistics for the result maps (`tm2d_utils.detection`); SciPy is needed for p-value and GEV functions, and visualization helpers.

Some scripts are also available for estimating the LPP angle and running basic full-micrograph matching and per-particle/per-micrograph refinement.

## Requirements

- Python >= 3.10
- `tm2d`, which needs a working Vulkan/vkdispatch setup

All dependencies are listed in `pyproject.toml`.

## Installation

From a local checkout:

```bash
cd /path/to/tm2d-utils
python -m pip install .
```

For development, install in editable mode:

```bash
python -m pip install -e .
```
