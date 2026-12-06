# Engineering workflow

## Initial publication
- [x] Keep the original ManagerBased multi-robot infrastructure as the public project.
- [x] Pin Isaac Lab as an upstream submodule.
- [x] Exclude historical company material, credentials, datasets and model artifacts.
- Validate the publication inventory and Python compilation before each publication.
- Commit, push and compare remote/local commit IDs before reporting synchronization.

## Daily work
Use a task branch, implement a reviewable change, run relevant checks, review the staged diff, commit and immediately push. Repeat for each validated change. Integrate a completed task through a pull request.

Package discovery/resources come from pyproject.toml and tracked Git files. Review every newly included source/doc before staging; the hygiene gate rejects generated/private artifacts and oversized files. Historical company material remains outside Git.

## Experiments
Record code/runtime/data revisions, training arguments, checkpoint location and SHA-256, metrics and validation scope. Keep large artifacts outside Git. Redact machine-specific paths and private infrastructure.

CPU CI checks Ruff, source tests, publication hygiene and an isolated staged-wheel installation. GPU execution requires an explicit check on a suitable NVIDIA machine. Passing CPU CI does not establish training quality. Agent instructions are in AGENTS.md.
