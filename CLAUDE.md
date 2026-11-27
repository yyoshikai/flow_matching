# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Research code for 3D molecule generation with flow matching (discrete flow matching for atom/charge/bond types + continuous flow for coordinates), trained on the UniMol ligand dataset. There is no test suite, linter config, or package build; work is driven by experiment scripts.

## Environment

- Python ≥3.12 is required (PEP 695 generics like `class Path[D, Tgt, BPred]`, `itertools.batched`). The venv is `.venv` (a symlink to a shared venv outside the repo).
- Key deps: torch, rdkit, openbabel, egnn_pytorch, scipy, pandas, lmdb.
- `src/chem` is a symlink to `../../cplm/src/chem` (another repo); it is not edited here.
- Data root comes from `$WORKDIR` (`src/utils/path.py`, defaults to three directories above that file, i.e. `/workspace`). UniMol data is read from `$WORKDIR/cheminfodata/unimol` as LMDB.
- Always run scripts as modules from the repo root so `src.` / `mol.` imports resolve.

## Commands

```bash
# Train (fails if mol/trains/<studyname> already exists; requires CUDA)
python -m mol.train --studyname <name> [--num-workers 28 --batch-size 256 ...]

# Quick smoke test (pattern used in train.sh)
rm -rf mol/trains/261001_test
python -m mol.train --studyname 261001_test/x --num-workers 28 --batch-size 256 --raise-unknown-error --max-step 5

# Generate from a checkpoint (reads mol/trains/<studyname>/args.yaml and models/<step>.pth)
python -m mol.generate --studyname <name> --gname <gen_name> --step 100000 --n-gen 100 --alpha-ratio 0.9
```

`train.sh` / `generate.sh` keep the run history. The current command sits at the top, and older runs are commented out inside `<< hist ... hist` heredocs. Study names are prefixed with a YYMMDD date (e.g. `261113_pad`).

## Outputs

- `mol/trains/<studyname>/`: `args.yaml`, `debug.log`, `loss.csv`, `models/{step}.pth` (every 10000 steps), `grads/`, `sample_data/{step}/` (dumps of the first training batches).
- `mol/generates/<gname>/<studyname>/<step>/`: `atom/coord/charge/bonds.npy` (full trajectories, shape `[B, T, ...]`) and `mols/{idx}.sdf` (final step).
- `experiments/` (gitignored) holds analysis notebooks and `main.md` (TODOs and research notes, in Japanese).

## Architecture

**Generic FM core (`src/fm/`).** `src/fm/train.py` defines the abstractions: `Path[D, Tgt, BPred]` (`sample(data0, data1, t) -> (x_t, target)`, `update(datas, bpred, t0, t1)` for one sampling step, `criterion(targets, bpred) -> Loss`), `FMModel`, `Loss` (named and weighted loss list, merged with `Loss.cat`), `Streamer` (training hooks), `StopCriterion`, and the `train_fm` loop. `src/fm/utils.py` provides the hooks (`SaveModelStreamer`, `SaveLossStreamer`, etc.) and step-set containers (`AmpContainer`, `RepeatContainer`, `CatContainer`) that decide on which steps a hook fires. Note: `generate()` in `src/fm/train.py` uses a different `update` signature and is not used by `mol/generate.py`.

**Molecule implementation (`mol/train.py`, almost everything lives here):**
- A molecule is `Mol = (atoms[N], coords[N,3], charges[N], bonds[N,N])`, padded to `--n-atom` (default 80). The `MolDataset` vocabulary depends on args: atoms are `['PAD'] + atoms.txt (+ 'MASK')`; bonds are `['PAD'] (+ 'None') + rdkit BondTypes (+ 'MASK')`, controlled by `--init-atom/--init-bond/--bond-none`. Index meanings therefore change between runs, so always decode through `mdata.atoms` / `mdata.bonds`.
- `MolDataset` yields `(data0, data1)` pairs: noise and the real molecule. Coordinates are centered, aligned with OT (Hungarian permutation plus rotation), and padded according to `--padding`.
- Paths: `DenoiseDiscPath` handles discrete tokens (κ schedule from `cubic_kappa`, with an optional `alpha` stochasticity used only during generation via `--alpha-ratio`). `SymPath` wraps it for the symmetric bond matrix (upper triangle). For coordinates, `DenoiseContPath` / `VectorContPath` are selected by `--coord-path`. `TuplePath` combines the 4 paths with the loss weights `[1, coord_loss, 1, bond_loss]`.
- Data pipeline: `MolDataset` → `PathSampleDataset` (samples t from `get_ts`) → `ErrorNoneDataset` (turns known errors such as too-large molecules or unknown atoms into `None`, which are filtered out; `--raise-unknown-error` raises anything else) → DataLoader → `itertools.batched`. Batches are Python lists of tuples, which the model stacks itself.
- Model: `MolFMModel` = backbone (`AttnMolBackbone` by default, using `mol/graph_attn.py` pair-biased attention; or `EGNNMolBackbone`) + 4 heads (atom, coord, charge, bond). Heads receive `(x_node_inv, x_node_equiv, x_pair, coords)`.
- `get_mol_path(args, gargs, split)` and `get_model(args, mdata)` are the shared builders that `mol/generate.py` imports. When adding a training arg that affects the path or model, older runs' `args.yaml` won't have it, so read it with `getattr(args, name, default)` (as done for `bond_none`) to keep old studies generatable.

**`src/data/`, `src/utils/`** hold generic dataset wrappers (LMDB, Subset, etc.), the logger, seeding, and path helpers shared with sibling projects.
