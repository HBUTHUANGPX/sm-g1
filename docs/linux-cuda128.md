# Linux CUDA 12.8 deployment

Isaac Lab source remains pinned to `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`
(v3.0.0). Its lockfile selects Torch 2.11.0 / torchvision 0.26.0 with CUDA 13.
A container image does not upgrade the host NVIDIA driver. On a driver that
cannot initialize CUDA 13, use the CUDA 12.8 builds of the same Torch versions.
This is an explicit deployment override, not a change to the training algorithm
or the upstream submodule.

Create an isolated environment; do not modify another project's environment:

```bash
export UV_PROJECT_ENVIRONMENT=/absolute/path/to/dedicated-environment
uv sync --project IsaacLab --locked --extra importers --extra ovphysx
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
  --index https://download.pytorch.org/whl/cu128 \
  'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128' pytest pyyaml
"$UV_PROJECT_ENVIRONMENT/bin/python" -m pip install --no-build-isolation --no-deps -e .
"$UV_PROJECT_ENVIRONMENT/bin/python" -c \
  'import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device="cuda"))'
```

Running `uv sync` again restores the upstream cu130 selection; reapply the
explicit wheel override afterward. Keep the environment on a local disk when
possible: cross-filesystem installs can turn hardlinks into expensive copies.
No global proxy or driver configuration is part of this recipe.

Warp remains 1.17.0 and Newton remains 1.6.1. Warp reports its own CUDA toolkit
version (12.9 in the tested Linux wheel), which is distinct from Torch's 12.8
build. Device discovery alone is insufficient: run the existing G1 environment
check before starting a training experiment.

```bash
"$UV_PROJECT_ENVIRONMENT/bin/python" -m supermimic train --robot g1 \
  --backend newton --mode check --recovery --num-envs 64 --clip-limit 1 \
  --data-root /absolute/path/to/data --log-dir /absolute/path/to/new-check-output
```

Training remains opt-in. Neither environment installation nor this check resumes
a stopped experiment. For a Docker-capable host, the official
`nvcr.io/nvidia/isaac-lab:3.0.0-kitless` image is an alternative; host driver
compatibility must still be verified. See the
[official installation guide](https://docs.nvidia.com/isaaclab/3.0/isaac-lab/installation).

## Fresh installation and fixed dependency snapshot

The [engineering acceptance record](archive/results/2026-12-02-engineering.md#fresh-directory-environment-recipe) provides an empty-venv recipe, the final fixed package list, dependency corrections and actual native test results. It distinguishes verified download-cache installation from a cold-network download. Keep all environment/cache paths in your authorized persistent private workspace.
