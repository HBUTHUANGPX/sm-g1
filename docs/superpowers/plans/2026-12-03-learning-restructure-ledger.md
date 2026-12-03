# Learning restructuring execution ledger

- Batch 1 started from clean main d2ce05c on hpx_codex/learning-restructure.
- Runtime: Python 3.12.16, Torch 2.11.0+cu128, Newton 1.6.1, Warp 1.17.0, MuJoCo-Warp 3.12.0, RTX 4090. Allocator overrides unset. IsaacLab submodule e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4; installed distribution metadata says 28.0.0, source pin is authoritative.
- Baseline is an isolated fixed-revision worktree; private runtime and completed experiments unchanged.
- Ruling: frozen test modules load from Git history and CI fetches history, rather than shipping duplicate implementation fixtures. Release-only tests skip the Git comparisons explicitly; native acceptance runs from a checkout.

- Pre-flight interfaces: Task 2 model/factory ABI feeds 4/5; Task 3 Replay API feeds 4; Task 4 ownership feeds 5/6. No signature conflict; keep thin old exports and one owner. Task 1 fresh baseline: 299 passed; focused ABI/import/architecture tests 28 passed.
