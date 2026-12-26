# Aligning Inductive Bias for Data-Efficient Generalization in State Space Models

Code for Task-Dependent Initialization (TDI), by **Qiyu Chen and Guozhang Chen**, Peking University.

## Reproduction

Create and activate the environment described in the relevant component README. Run commands from the repository root.

| Experiments | Setup and data | Command |
| --- | --- | --- |
| Kernel eigendecomposition | [Kernel regression](kernel_regression/README.md) | `python scripts/reproduce.py --experiment kernel-check` |
| Kernel regression | [Kernel regression](kernel_regression/README.md) | `python scripts/reproduce.py --experiment kernel` |
| One-layer SSMs | [RNN](RNN/README.md) | `python scripts/reproduce.py --experiment one-layer` |
| Deep SSMs | [SSM](ssm/README.md) | `python scripts/reproduce.py --experiment deep` |
| Extended training | [SSM](ssm/README.md) | `python scripts/reproduce.py --experiment extended` |
| First-layer vs. all-layer TDI (Table F.10) | [SSM](ssm/README.md#all-layer-comparison) | `python scripts/reproduce.py --experiment all-layer --variants first-all-h all` |
| Label permutation | [SSM](ssm/README.md) | `python scripts/reproduce.py --experiment label-permutation` |

Use `--datasets`, `--variants`, `--ratios`, and `--seeds` to select runs. `--dry-run` prints commands; `--check-config` validates RNN/SSM configurations without training. W&B is disabled by default. Deep experiments default to one GPU and the PyTorch `naive` kernel backend.

Table F.10 keeps the number of independent SSMs fixed at `H` in every layer and varies which layers receive TDI.

## Citation

```bibtex
@inproceedings{chen2026aligning,
  title={Aligning Inductive Bias for Data-Efficient Generalization in State Space Models},
  author={Qiyu Chen and Guozhang Chen},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=hr5OmcgyP5}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable metadata.

## Acknowledgments and licenses

We thank the authors of [state-spaces/s4](https://github.com/state-spaces/s4) (S4, S4D, HiPPO and training infrastructure) and [Pehlevan-Group/kernel-generalization](https://github.com/Pehlevan-Group/kernel-generalization) (kernel-regression theory utilities). Upstream references are in [NOTICE](NOTICE).

The default license is [Apache-2.0](LICENSE). Kernel regression retains its upstream [MIT license](kernel_regression/LICENSE). Dataset terms belong to their providers.
