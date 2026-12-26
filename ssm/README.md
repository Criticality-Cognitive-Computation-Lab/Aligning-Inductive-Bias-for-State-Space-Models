# Deep SSMs

From the repository root, create the recorded Linux/CUDA environment (PyTorch 2.0, Lightning 2.0.4 and compatible torchtext):

```bash
conda env create -f ssm/s4env.yml
conda activate s4
python scripts/reproduce.py --experiment deep --datasets mnist --check-config
python scripts/reproduce.py --experiment deep --datasets mnist
```

Omit `--datasets` for all eight tasks. Default variants are `baseline`, `tdi`, `frozen`; seeds are `0,42,218,18,2218`. Recipes and ratio grids are in [`scripts/deep_recipes.json`](../scripts/deep_recipes.json). Main runs use `n_ssm=H` in the first layer and `n_ssm=1` thereafter. In the main sweep, Frequency Classification uses `batch_size=min(64, subset size)` and `drop_last=false`.

The default `naive` backend needs no custom extension. Accelerated `--backend cuda` or `--backend keops` requires the [upstream structured kernels](https://github.com/state-spaces/s4#structured-kernels). CPU checks can use `--override trainer.accelerator=cpu --override loader.num_workers=0`.

## Data and outputs

Frequency data are generated locally; MNIST, CIFAR-10 and Speech Commands download automatically. For [Long Range Arena](https://github.com/google-research/long-range-arena), prepare:

- ListOps: `basic_train.tsv`, `basic_val.tsv`, `basic_test.tsv` in `ssm/data/listops/`.
- Pathfinder: the complete Pathfinder32 tree in `ssm/data/pathfinder/pathfinder32/`, including images and metadata.

`DATA_PATH` changes the data base directory. ListOps spectrum estimation uses token IDs before embedding. Outputs and checkpoints go to `ssm/outputs/`; CSV metrics appear in each run's `metrics/version_*/metrics.csv`. W&B is optional via `--wandb-mode offline` or `--wandb-mode online --override wandb.project=your-project`.

## Ablations

```bash
python scripts/reproduce.py --experiment extended
python scripts/reproduce.py --experiment all-layer --variants first-all-h all
python scripts/reproduce.py --experiment label-permutation
```

Extended training uses 100 epochs on MNIST and 50 on frequency classification. Label permutation affects spectrum estimation only; supervised training retains true labels. All-layer TDI reuses the input task spectrum across layers.

### All-layer comparison

| Variant | Layers initialized with TDI | Independent SSMs per layer |
| --- | --- | --- |
| `first` | First | `[H,1,...]` |
| `first-all-h` | First | `[H,H,...]` |
| `all` | All | `[H,H,...]` |

Table F.10 compares `first-all-h` (first-layer TDI) with `all` (all-layer TDI). Both use `H` independent SSMs per layer, where `H` is the model width. The separate `first` variant uses the main experiments' configuration, with one shared SSM in each subsequent layer.

For Frequency Classification in Table F.10, the batch sizes are 46, 100 and 128 at training ratios 0.00464, 0.01000 and 0.02154, respectively.

Derived from [state-spaces/s4](https://github.com/state-spaces/s4). See [NOTICE](../NOTICE) for S4/S4D/HiPPO references. License: [Apache-2.0](LICENSE).
