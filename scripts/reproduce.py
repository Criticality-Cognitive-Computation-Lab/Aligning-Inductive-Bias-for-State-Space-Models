#!/usr/bin/env python3
"""Run or inspect the paper's experiment commands from any working directory."""

import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RECIPES = json.loads((Path(__file__).with_name("deep_recipes.json")).read_text())
ONE_LAYER_EPOCHS = {
    "binary_freq_classification": 15, "mnist": 15, "ecg5000": 15,
    "forda": 10, "fordb": 15, "twopatterns": 15, "wafer": 10,
}
ONE_LAYER_RATIOS = ["0.01", "0.02", "0.04", "0.08", "0.16", "0.32", "0.64", "1.0"]
ABLATION_RATIOS = {
    "extended": {"mnist": ["0.02154", "0.21544"],
                 "freq_classification": ["0.02154", "0.10000", "0.21544"]},
    "all-layer": {name: ["0.00464", "0.01000", "0.02154"]
                  for name in ["mnist", "cifar", "freq_classification"]},
    "label-permutation": {name: ["0.02154", "0.04642", "0.10000"]
                          for name in ["mnist", "freq_classification"]},
}
DEFAULT_VARIANTS = {
    "deep": ["baseline", "tdi", "frozen"],
    "one-layer": ["standard_rnn", "baseline", "tdi"],
    "kernel": ["low"],
    "extended": ["baseline", "tdi"],
    "all-layer": ["first", "first-all-h", "all"],
    "label-permutation": ["baseline", "tdi", "permuted"],
}


@dataclass
class Run:
    cwd: Path
    argv: list


def replace_overrides(overrides, values):
    """Replace Hydra keys without leaving duplicate overrides."""
    keys = {key.lstrip("+") for key in values}
    result = [s for s in overrides if s.split("=", 1)[0].lstrip("+") not in keys]
    return result + [f"{key}={value}" for key, value in values.items()]


def make_runs(args):
    experiment = args.experiment
    if experiment == "kernel-check":
        if args.datasets or args.variants or args.ratios or args.seeds:
            raise ValueError("kernel-check uses the settings embedded in exp1.py")
        return [Run(ROOT / "kernel_regression/exp1", [args.python, "exp1.py"])]

    allowed = (list(ONE_LAYER_EPOCHS) if experiment == "one-layer" else
               ["synthetic_low", "synthetic_high"] if experiment == "kernel" else
               list(RECIPES) if experiment == "deep" else list(ABLATION_RATIOS[experiment]))
    datasets = args.datasets or allowed
    variants = args.variants or DEFAULT_VARIANTS[experiment]
    invalid = set(datasets) - set(allowed)
    if invalid:
        raise ValueError(f"Unsupported datasets {sorted(invalid)}; choose from {allowed}")
    invalid = set(variants) - set(DEFAULT_VARIANTS[experiment])
    if experiment == "kernel":
        invalid -= {"mid", "high"}
    if invalid:
        raise ValueError(f"Unsupported variants: {sorted(invalid)}")
    if experiment == "kernel" and args.ratios:
        raise ValueError("kernel regression uses its own sample-size grid, not training ratios")
    if args.ratios and any(not 0 < float(r) <= 1 for r in args.ratios):
        raise ValueError("Training ratios must lie in (0, 1]")
    runs = []
    for dataset in datasets:
        if experiment == "kernel":
            for variant, seed in itertools.product(variants, args.seeds or [42]):
                extra = []
                for value in args.override:
                    key, sep, val = value.partition("=")
                    extra.extend(["--" + key] + ([val] if sep else []))
                runs.append(Run(ROOT / "kernel_regression/exp2", [
                    args.python, "-m", "exp2", "--dataset", dataset,
                    "--init", variant, "--seed", str(seed), *extra,
                ]))
            continue
        seeds = args.seeds or ([42, 123, 1024] if experiment == "one-layer" else [0, 42, 218, 18, 2218])
        ratios = args.ratios or (ONE_LAYER_RATIOS if experiment == "one-layer" else
                                RECIPES[dataset]["ratios"] if experiment == "deep" else
                                ABLATION_RATIOS[experiment][dataset])
        if experiment == "one-layer":
            overrides = [
                f"dataloader.dataset={dataset}", "dataloader.sequence=true",
                "dataloader.download=true", "model.name=ESN", "model.hidden_size=128",
                "model.nonlinearity=linear", f"trainer.epochs={ONE_LAYER_EPOCHS[dataset]}",
                "sweep.enabled=true", "sweep.methods=[" + ",".join(variants) + "]",
                "sweep.ratios=[" + ",".join(ratios) + "]",
                "sweep.seeds=[" + ",".join(map(str, seeds)) + "]",
            ]
            runs.append(Run(ROOT / "RNN", [args.python, "main.py", *overrides, *args.override]))
            continue
        for ratio, seed, variant in itertools.product(ratios, seeds, variants):
            recipe_variant = variant if experiment == "deep" else "baseline" if variant == "baseline" else "tdi"
            overrides = [s.format(ratio=ratio, seed=seed)
                         for s in RECIPES[dataset]["variants"][recipe_variant]]
            replacements = {
                "+model.layer.backend": args.backend,
                "model.tdi_scope": "first_layer", "model.layer.n_ssm": "1",
                "train.test": "true",
            }
            if args.wandb_mode == "disabled":
                replacements["wandb"] = "null"
            else:
                replacements.update({"wandb.mode": args.wandb_mode,
                                     "wandb.project": "tdi", "wandb.group": variant})
            if dataset == "freq_classification":
                # The all-layer ablation used a larger batch size than the main sweep.
                batch_size = 128 if experiment == "all-layer" else 64
                replacements.update({"loader.drop_last": "false",
                                     "loader.batch_size": str(min(batch_size, max(1, int(10000 * float(ratio)))))})
            if experiment == "extended":
                replacements["trainer.max_epochs"] = "100" if dataset == "mnist" else "50"
            elif experiment == "all-layer":
                if dataset == "freq_classification":
                    replacements["trainer.max_epochs"] = "20"
                if variant in {"first-all-h", "all"}:
                    replacements.update({"model.layer.n_ssm": "null", "model.first_layer_n_ssm": "null"})
                if variant == "all":
                    replacements["model.tdi_scope"] = "all_layers"
            elif experiment == "label-permutation":
                # The published time-to-80% comparisons use the extended trajectories.
                replacements["trainer.max_epochs"] = "100" if dataset == "mnist" else "50"
                replacements["model.task_spectrum.label_permutation.enabled"] = str(variant == "permuted").lower()
                replacements["model.task_spectrum.label_permutation.seed"] = str(seed)
            overrides = replace_overrides(overrides, replacements)
            # Every run gets its own local output directory; W&B is optional.
            overrides.append(f"train.name={experiment}_{dataset}_{variant}_ratio{ratio}_seed{seed}")
            runs.append(Run(ROOT / "ssm", [args.python, "-m", "train", *overrides, *args.override]))
    return runs


def check_config(run):
    """Compose actual Hydra config files without importing GPU/training libraries."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if run.cwd.name == "ssm":
        overrides = run.argv[3:]
    elif run.cwd.name == "RNN":
        overrides = run.argv[2:]
    else:
        raise ValueError("--check-config is available for Hydra experiments, not kernel scripts")
    # The upstream training code registers this resolver for checked-in arithmetic.
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", lambda expression: eval(expression, {"__builtins__": {}}, {}))
    with initialize_config_dir(version_base="1.1", config_dir=str(run.cwd / "configs")):
        cfg = compose(config_name="config", overrides=overrides)
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    return cfg


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=["kernel-check", *DEFAULT_VARIANTS])
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--ratios", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--backend", choices=["naive", "cuda", "keops"], default="naive")
    parser.add_argument("--wandb-mode", choices=["disabled", "offline", "online"], default="disabled")
    parser.add_argument("--python", default=sys.executable, help="Python in the active experiment environment")
    parser.add_argument("--override", action="append", default=[], help="Hydra key=value (kernel: argparse key=value)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print commands without training")
    mode.add_argument("--check-config", action="store_true", help="Compose and resolve every Hydra configuration")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    try:
        runs = make_runs(args)
        for run in runs:
            if args.dry_run:
                print(f"cd {shlex.quote(str(run.cwd))} && {shlex.join(run.argv)}")
            elif args.check_config:
                check_config(run)
            else:
                print(f"Running in {run.cwd}: {shlex.join(run.argv)}", flush=True)
                subprocess.run(run.argv, cwd=run.cwd, check=True)
        if args.check_config:
            print(f"Successfully composed and resolved {len(runs)} configurations.")
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
