import os
import logging
import torch
import torch.nn as nn
import hydra
from omegaconf import DictConfig, OmegaConf
from configs.schema import Config

from utils import (
    build_experiment_plan,
    get_loader,
    get_model,
    get_num_classes,
    get_sheduler,
    set_device,
    slugify,
    test_epoch,
    train_epoch,
)
from utils.plotter import plot_losses, plot_accuracies, plot_by_ratio, plot_first_epoch_performance, plot_best_epoch_performance
from hydra.core.hydra_config import HydraConfig
import numpy as np
##TODO: Directly construct A matrix in RNN instead of using backprop to learn it
##TODO: Compare with other vanilla RNN variants in literature
log = logging.getLogger(__name__)

def run_experiment(cfg: Config) -> tuple:
    """
    Runs a single experiment with the given configuration and returns the results.
    """
    # Log the configuration
    log.info("--- Experiment Configurations ---")
    for line in OmegaConf.to_yaml(cfg).strip().split('\n'):
        log.info(line)
    log.info("---------------------------------")

    device = set_device(cpu=False)
    torch.manual_seed(cfg.trainer.seed)
    np.random.seed(cfg.trainer.seed)
    log.info(f'Using device: {device}')

    try:
        hydra_cfg = HydraConfig.get()
        output_dir = (
            hydra_cfg.runtime.output_dir
            if hydra_cfg is not None
            and hasattr(hydra_cfg, "runtime")
            and hasattr(hydra_cfg.runtime, "output_dir")
            else os.getcwd()
        )
    except Exception:
        output_dir = os.getcwd()

    artifact_dir = os.path.join(
        output_dir,
        "figures",
        "artifacts",
        f"dataset_{cfg.dataloader.dataset}",
        f"seed_{cfg.trainer.seed}",
        f"ratio_{cfg.dataloader.train_subset_ratio}",
    )

    dataloader_cfg = OmegaConf.to_container(cfg.dataloader, resolve=True)
    train_loader, test_loader = get_loader(**dataloader_cfg)
    num_classes = get_num_classes(
        dataloader_cfg['dataset'],
        **{key: value for key, value in dataloader_cfg.items() if key != 'dataset'},
    )
    cfg.model.num_classes = num_classes
    log.info("Dataset: %s, Number of classes: %d", cfg.dataloader.dataset, num_classes)
    log.info("Train samples: %d, Test samples: %d", len(train_loader.dataset), len(test_loader.dataset))
    log.info("Dataloaders: Train batches=%d, Test batches=%d", len(train_loader), len(test_loader))
    sample_data, _ = next(iter(train_loader))
    if cfg.dataloader.sequence:
        _, seq_len, input_size = sample_data.shape
    else:
        _, c, h, w = sample_data.shape
        seq_len = h
        input_size = w * c
    
    spectral_bias_enabled = bool(cfg.model.spectral_bias.enabled) if 'spectral_bias' in cfg.model else False
    if cfg.model.tdi or spectral_bias_enabled:
        if cfg.model.tdi:
            log.info("Task-Dependent Initialization enabled.")
        if spectral_bias_enabled:
            log.info("Task-conditioned spectral bias enabled.")
        model = get_model(cfg.model.name,
                      input_size=input_size,
                      **cfg.model,
                      device=device,
                      trainloader=train_loader,
                      artifact_dir=artifact_dir,
                      ).to(device)
    else:
        log.info("Task-Dependent Initialization disabled.")
        model = get_model(cfg.model.name,
                      input_size=input_size,
                      device=device,
                      **cfg.model).to(device)
    log.info("Model architecture:")
    for line in str(model).split('\n'):
        log.info(f"  {line}")

    total_params = 0
    trainable_params = 0
    log.info("Model parameters:")
    for name, param in model.named_parameters():
        num = param.numel()
        total_params += num
        if param.requires_grad:
            trainable_params += num
        log.info("  %s shape=%s dtype=%s params=%d requires_grad=%s",
                 name, str(tuple(param.shape)), str(param.dtype), int(num), str(param.requires_grad))

    log.info("Total parameters: %d", total_params)
    log.info("Trainable parameters: %d (%.2f%%)", trainable_params, 100.0 * trainable_params / (total_params if total_params else 1))
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), 
                                 lr=cfg.trainer.lr, 
                                 weight_decay=cfg.trainer.wd)
    
    scheduler = get_sheduler(optimizer,
                            scheduler_type=cfg.scheduler.type,
                            **cfg.trainer,
                            **cfg.scheduler)
    log.info("Criterion: %s", str(criterion))
    log.info("Optimizer:")
    for line in str(optimizer).split('\n'):
        log.info(f"  {line}")
        
    log.info("Scheduler: %s, State: %s", type(scheduler).__name__, scheduler.state_dict())
    
    train_losses, test_losses, train_accuracies, test_accuracies = [], [], [], []

    for epoch in range(1, cfg.trainer.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc = test_epoch(model, test_loader, criterion, device)
        
        # Scheduler step
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(test_loss)
        else:
            scheduler.step()
            
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
        
        log.info("Epoch %d/%d: Train Loss=%.4f, Train Acc=%.4f | Test Loss=%.4f, Test Acc=%.4f | LR=%.6f",
                     epoch, cfg.trainer.epochs, train_loss, train_acc, test_loss, test_acc, optimizer.param_groups[0]['lr'])

    # Plotting for individual experiment
    FIG_DIR = output_dir
    
    #exp_name = f"TDI_{cfg.model.tdi}_TrainW_{cfg.model.train_W}_Ratio_{cfg.dataloader.train_subset_ratio}"
    #EXP_FIG_DIR = os.path.join(FIG_DIR, "figures", exp_name)
    #os.makedirs(EXP_FIG_DIR, exist_ok=True)
    
    #plot_losses(train_losses, test_losses, dataset_name=cfg.dataloader.dataset, filepath=EXP_FIG_DIR)
    #plot_accuracies(train_accuracies, test_accuracies, dataset_name=cfg.dataloader.dataset, filepath=EXP_FIG_DIR)
    #log.info("Individual experiment plots saved to %s", EXP_FIG_DIR)
    
    return train_losses, test_losses, train_accuracies, test_accuracies

## TODO: Wrap an Experiment class to manage different configs and runs
@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: Config) -> None:
    experiment_plan = build_experiment_plan(cfg)
    seeds = list(cfg.sweep.seeds) if cfg.sweep.enabled else [cfg.trainer.seed]

    all_results = []
    for i, experiment in enumerate(experiment_plan):
        num_seeds = len(seeds)
        log.info(
            "--- Starting Experiment Set %d/%d: %s | ratio=%.4f | seeds=%d ---",
            i + 1,
            len(experiment_plan),
            experiment['label'],
            experiment['ratio'],
            num_seeds,
        )
        
        # Store results for each seed
        seed_train_losses, seed_test_losses, seed_train_accuracies, seed_test_accuracies = [], [], [], []

        for seed_idx, seed in enumerate(seeds):
            log.info(f"--- Running Seed {seed_idx+1}/{num_seeds} (seed={seed}) ---")
            
            # Create a mutable copy of the base config and merge overrides
            run_cfg = OmegaConf.merge(cfg, OmegaConf.create(experiment['override']))
            # Set the seed for the current run
            run_cfg.trainer.seed = seed
            run_cfg.dataloader.seed = seed

            # Run the experiment and collect results
            train_losses, test_losses, train_accuracies, test_accuracies = run_experiment(run_cfg)
            
            seed_train_losses.append(train_losses)
            seed_test_losses.append(test_losses)
            seed_train_accuracies.append(train_accuracies)
            seed_test_accuracies.append(test_accuracies)

        # Average the results across seeds
        avg_train_losses = np.mean(seed_train_losses, axis=0).tolist()
        avg_test_losses = np.mean(seed_test_losses, axis=0).tolist()
        avg_train_accuracies = np.mean(seed_train_accuracies, axis=0).tolist()
        avg_test_accuracies = np.mean(seed_test_accuracies, axis=0).tolist()

        # Use the config from the last run to get metadata (they are the same for the set)
        final_run_cfg = OmegaConf.merge(cfg, OmegaConf.create(experiment['override']))
        spectral_bias_enabled = bool(final_run_cfg.model.spectral_bias.enabled) if 'spectral_bias' in final_run_cfg.model else False
        spectral_bias_mode = final_run_cfg.model.spectral_bias.mode if spectral_bias_enabled else 'off'
        spectral_bias_dynamic_dt = (
            bool(final_run_cfg.model.spectral_bias.dynamic_dt.enabled)
            if spectral_bias_enabled and 'dynamic_dt' in final_run_cfg.model.spectral_bias
            else False
        )
        exp_name = f"{slugify(experiment['method'])}_ratio_{final_run_cfg.dataloader.train_subset_ratio}"
        
        all_results.append({
            'name': exp_name,
            'method': experiment['method'],
            'label': experiment['label'],
            'family': experiment['family'],
            'tdi': final_run_cfg.model.tdi,
            'train_W': final_run_cfg.model.train_W,
            'spectral_bias_enabled': spectral_bias_enabled,
            'spectral_bias_mode': spectral_bias_mode,
            'spectral_bias_dynamic_dt': spectral_bias_dynamic_dt,
            'ratio': final_run_cfg.dataloader.train_subset_ratio,
            'train_losses': avg_train_losses,
            'test_losses': avg_test_losses,
            'train_accuracies': avg_train_accuracies,
            'test_accuracies': avg_test_accuracies,
        })
        
        log.info(f"--- Finished Experiment Set {i+1}/{len(experiment_plan)} ---")

    # Plot combined results
    try:
        hydra_cfg = HydraConfig.get()
        FIG_DIR = (
            hydra_cfg.runtime.output_dir
            if hydra_cfg is not None
            and hasattr(hydra_cfg, "runtime")
            and hasattr(hydra_cfg.runtime, "output_dir")
            else os.getcwd()
        )
    except Exception:
        FIG_DIR = os.getcwd()
    
    COMBINED_FIG_DIR = os.path.join(FIG_DIR, "figures", "combined")
    os.makedirs(COMBINED_FIG_DIR, exist_ok=True)

    # New plotting functions
    plot_by_ratio(all_results, dataset_name=cfg.dataloader.dataset, filepath=COMBINED_FIG_DIR)
    plot_first_epoch_performance(all_results, dataset_name=cfg.dataloader.dataset, filepath=COMBINED_FIG_DIR)
    plot_best_epoch_performance(all_results, dataset_name=cfg.dataloader.dataset, filepath=COMBINED_FIG_DIR)
    log.info("Combined plots saved to %s", COMBINED_FIG_DIR)
    
if __name__ == '__main__':
    main()
