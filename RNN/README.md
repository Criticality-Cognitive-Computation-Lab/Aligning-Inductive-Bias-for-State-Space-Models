# One-layer SSMs

From the repository root, create the recorded Linux environment:

```bash
conda env create -f RNN/environment.yml
conda activate rnn
python scripts/reproduce.py --experiment one-layer
```

Datasets: `binary_freq_classification`, `mnist`, `ecg5000`, `forda`, `fordb`, `twopatterns`, `wafer`. Methods: `standard_rnn`, `baseline`, `tdi`; hidden size 128; seeds `42,123,1024`; eight training-data ratios from 0.01 to 1. Epochs are 15, except FordA and Wafer use 10. Full settings are in `configs/config.yaml` and the launcher.

Frequency data are generated locally. MNIST and missing UCR files are downloaded automatically. For offline UCR data, place `<Dataset>_TRAIN.ts` and `<Dataset>_TEST.ts` under `RNN/data/<Dataset>/` and add `--override dataloader.download=false`. Run artifacts go to `RNN/outputs/`.

```bash
python scripts/reproduce.py --experiment one-layer --datasets mnist --check-config
```

See the [root README](../README.md) for citation and [NOTICE](../NOTICE) for attribution. License: [Apache-2.0](LICENSE).
