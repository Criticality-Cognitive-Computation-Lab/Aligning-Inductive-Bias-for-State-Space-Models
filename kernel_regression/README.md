# Kernel regression

From the repository root, create the recorded Linux environment:

```bash
conda env create -f kernel_regression/environment.yml
conda activate kg
python scripts/reproduce.py --experiment kernel-check
python scripts/reproduce.py --experiment kernel
```

`kernel-check` downloads MNIST and runs whitened/unwhitened kernel eigendecomposition. `kernel` generates the matched and mismatched synthetic frequency tasks, with low-frequency initialization and 50 regression repeats. CUDA is used when available.

Use `--dry-run` to inspect commands. `--variants mid high` selects additional initializations; `--override more_config` enables the regularization sweep. Plots are written beside the experiment scripts. Run `python -m exp2 --help` from `kernel_regression/exp2/` for other options.

Theory utilities derive from [Pehlevan-Group/kernel-generalization](https://github.com/Pehlevan-Group/kernel-generalization). License: [MIT](LICENSE). See the [root README](../README.md#citation) for citation.
