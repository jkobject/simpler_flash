# A simpler flash attention package

[![codecov](https://codecov.io/gh/jkobject/simpler_flash/graph/badge.svg?token=3W3Y1VKWBH)](https://codecov.io/gh/jkobject/simpler_flash)
[![CI](https://github.com/jkobject/simpler_flash/actions/workflows/main.yml/badge.svg)](https://github.com/jkobject/simpler_flash/actions/workflows/main.yml)
[![PyPI version](https://badge.fury.io/py/simpler_flash.svg)](https://badge.fury.io/py/simpler_flash)
[![Downloads](https://pepy.tech/badge/simpler_flash)](https://pepy.tech/project/simpler_flash)
[![Downloads](https://pepy.tech/badge/simpler_flash/month)](https://pepy.tech/project/simpler_flash)
[![Downloads](https://pepy.tech/badge/simpler_flash/week)](https://pepy.tech/project/simpler_flash)
[![GitHub issues](https://img.shields.io/github/issues/jkobject/simpler_flash)](https://img.shields.io/github/issues/jkobject/simpler_flash)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14749466.svg)](https://doi.org/10.5281/zenodo.14749466)

a full suite of fast:
- flash attention mechanisms with triton,
- flashattention with pytorch,
- flash-hyperattention,
- flash-softpick attention,
- flash-adasplash,
- flash criss-cross attention.

## Installation

The standard PyTorch backend supports Python 3.10–3.15 on CPU, Apple MPS and CUDA.
Install from PyPI in a uv project with:

```bash
uv add simpler-flash
```

For the experimental Triton kernels on Linux with a compatible NVIDIA GPU, use
`uv add 'simpler-flash[flash]'`. The PyTorch version determines the compatible
Triton version. Use `attn_type="normal"` for the portable backend.

To test a checkout, run `uv run --with pytest pytest -ra`. The tests use synthetic
data and skip unavailable accelerators. Add `--extra flash` before `--with` on a
CUDA machine to exercise the optional kernels.

## Usage

```python
import torch
from simpler_flash import FlashTransformer

transformer = FlashTransformer(
    d_model=64,
    nhead=4,
    nlayers=2,
    attn_type="normal",
    checkpointing=True,
)
encoding = torch.randn(2, 16, 64)
output, qkv = transformer(encoding, return_qkv=[1])
```

Use `mask_zeros` to pass a boolean tensor of shape `(batch, sequence)` where
`True` keeps a key. For normal and SoftPick attention, `bias` can be a shared
matrix or one matrix per batch item or head. Select the layers with `bias_layer`.

Other attention modes include `softpick`, `criss-cross`, `flash`, `flash-softpick`
and `hyper`. For criss-cross attention please cite the scPRINT-2 paper.
