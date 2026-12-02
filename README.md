# tm2d-utils

`tm2d-utils` holds the helper code that goes with [`tm2d`](https://github.com/sharhar/tm2d), a package for GPU-accelerated 2D template matching. `tm2d` contains the core algorithm. This package adds everything around it:

- loading structures and maps (PDB, MRC) and RELION sessions and star files;
- preparing images: normalization, downsampling, whitening and filtering;
- CTF presets and generation, and orientation sampling;
- ready-made runners for pixel and parameter searches, plus result post-processing;
- simulation and visualization helpers.

## Requirements

- Python >= 3.10
- `tm2d==0.4.0`, which in turn needs a working Vulkan/vkdispatch setup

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
