import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']


def _result_label(result):
    if 'label' in result:
        return result['label']
    return f"TDI={result['tdi']}, TrainW={result['train_W']}"


def _result_method(result):
    return result.get('method', _result_label(result))


def _result_family(result):
    if 'family' in result:
        return result['family']
    return 'tdi' if result.get('tdi', False) else 'baseline'


def _style_for_result(result):
    style_by_method = {
        'standard_rnn': '-.',
        'baseline': '--',
        'baseline_frozen': '--',
        'baseline_trainable': '-.',
        'tdi': ':',
        'tdi_frozen': ':',
        'tdi_trainable': (0, (3, 1, 1, 1)),
        'spectral_bias_hard': '-',
        'spectral_bias_hard_gated': (0, (5, 1, 1, 1)),
        'spectral_bias_soft': (0, (5, 1)),
        'spectral_bias_soft_gated': (0, (3, 1)),
    }
    style_by_family = {
        'standard_rnn': '-.',
        'baseline': '--',
        'tdi': ':',
        'spectral_bias': '-',
    }
    return style_by_method.get(_result_method(result), style_by_family.get(_result_family(result), '-'))


def _marker_for_result(result):
    marker_by_family = {
        'standard_rnn': 'D',
        'baseline': 'o',
        'tdi': 's',
        'spectral_bias': '^',
    }
    return marker_by_family.get(_result_family(result), 'o')

def plot_losses(train_losses, test_losses, dataset_name, filepath, filename='loss'):
    '''
    Save the file as filepath/{filename}_{datasetname}.pdf
    '''
    os.makedirs(filepath, exist_ok=True)
    save_path = os.path.join(filepath, f'{filename}_{dataset_name}.pdf')
    epochs = np.arange(1, len(train_losses) + 1)
    plt.figure()
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, test_losses, label='Test Loss')
    plt.title(f'Loss Curves for {dataset_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    
def plot_accuracies(train_accuracies, test_accuracies, dataset_name, filepath, filename='acc'):
    '''
    Save the file as filepath/{filename}_{datasetname}.pdf
    '''
    os.makedirs(filepath, exist_ok=True)
    save_path = os.path.join(filepath, f'{filename}_{dataset_name}.pdf')
    epochs = np.arange(1, len(train_accuracies) + 1)
    plt.figure()
    plt.plot(epochs, train_accuracies, label='Train Accuracy')
    plt.plot(epochs, test_accuracies, label='Test Accuracy')
    plt.title(f'Accuracy Curves for {dataset_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def plot_multiple_losses(results, dataset_name, filepath, filename='combined_loss'):
    '''
    Plot losses from multiple experiments on the same graph.
    `results` is a list of dicts, each containing 'name', 'train_losses', 'test_losses'.
    '''
    os.makedirs(filepath, exist_ok=True)
    save_path = os.path.join(filepath, f'{filename}_{dataset_name}.pdf')
    plt.figure()
    
    for result in results:
        epochs = np.arange(1, len(result['train_losses']) + 1)
        plt.plot(epochs, result['test_losses'], label=f"{result['name']} Test Loss")
        
    plt.title(f'Combined Test Loss Curves for {dataset_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def plot_multiple_accuracies(results, dataset_name, filepath, filename='combined_acc'):
    '''
    Plot accuracies from multiple experiments on the same graph.
    `results` is a list of dicts, each containing 'name', 'train_accuracies', 'test_accuracies'.
    '''
    os.makedirs(filepath, exist_ok=True)
    save_path = os.path.join(filepath, f'{filename}_{dataset_name}.pdf')
    plt.figure()

    for result in results:
        epochs = np.arange(1, len(result['train_accuracies']) + 1)
        plt.plot(epochs, result['test_accuracies'], label=f"{result['name']} Test Accuracy")

    plt.title(f'Combined Test Accuracy Curves for {dataset_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def plot_by_ratio(results, dataset_name, filepath):
    """
    Groups results by 'ratio' and plots loss/accuracy curves for each setting within that ratio.
    """
    if not results:
        return
        
    os.makedirs(filepath, exist_ok=True)
    df = pd.DataFrame(results)
    ratios = sorted(df['ratio'].unique())

    for ratio in ratios:
        ratio_df = df[df['ratio'] == ratio]
        ratio_results = ratio_df.to_dict('records')
        
        # --- Plot Losses for this ratio ---
        plt.figure(figsize=(10, 6))
        for result in ratio_results:
            epochs = np.arange(1, len(result['test_losses']) + 1)
            label = _result_label(result)
            plt.plot(epochs, result['test_losses'], label=label, linestyle=_style_for_result(result))
        
        plt.title(f'Test Loss Curves for {dataset_name} (Ratio: {ratio})')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        save_path_loss = os.path.join(filepath, f'loss_ratio_{ratio}.pdf')
        plt.savefig(save_path_loss)
        plt.close()

        # --- Plot Accuracies for this ratio ---
        plt.figure(figsize=(10, 6))
        for result in ratio_results:
            epochs = np.arange(1, len(result['test_accuracies']) + 1)
            label = _result_label(result)
            plt.plot(epochs, result['test_accuracies'], label=label, linestyle=_style_for_result(result))

        plt.title(f'Test Accuracy Curves for {dataset_name} (Ratio: {ratio})')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        save_path_acc = os.path.join(filepath, f'acc_ratio_{ratio}.pdf')
        plt.savefig(save_path_acc)
        plt.close()

def plot_first_epoch_performance(results, dataset_name, filepath):
    """
    Plots the performance (loss and accuracy) of the first epoch against the training subset ratio.
    """
    if not results:
        return

    os.makedirs(filepath, exist_ok=True)
    df = pd.DataFrame(results)
    
    # Extract first epoch data
    df['first_epoch_loss'] = df['test_losses'].apply(lambda x: x[0] if x else None)
    df['first_epoch_acc'] = df['test_accuracies'].apply(lambda x: x[0] if x else None)
    method_labels = (
        df[['method', 'label']]
        .drop_duplicates()
        .sort_values('label')
        .to_dict('records')
    )

    # --- Plot First Epoch Loss vs. Ratio ---
    plt.figure(figsize=(10, 6))
    for method_info in method_labels:
        setting_df = df[df['method'] == method_info['method']].sort_values('ratio')
        if not setting_df.empty:
            style = _style_for_result(setting_df.iloc[0].to_dict())
            marker = _marker_for_result(setting_df.iloc[0].to_dict())
            plt.plot(
                setting_df['ratio'],
                setting_df['first_epoch_loss'],
                marker=marker,
                linestyle=style,
                label=method_info['label'],
            )

    plt.title(f'First Epoch Test Loss vs. Subset Ratio for {dataset_name}')
    plt.xlabel('Train Subset Ratio')
    plt.ylabel('First Epoch Test Loss')
    plt.legend()
    plt.grid(True)
    plt.xscale('log') # Use log scale for ratio if it spans orders of magnitude
    save_path_loss = os.path.join(filepath, 'first_epoch_loss_vs_ratio.pdf')
    plt.savefig(save_path_loss)
    plt.close()

    # --- Plot First Epoch Accuracy vs. Ratio ---
    plt.figure(figsize=(10, 6))
    for method_info in method_labels:
        setting_df = df[df['method'] == method_info['method']].sort_values('ratio')
        if not setting_df.empty:
            style = _style_for_result(setting_df.iloc[0].to_dict())
            marker = _marker_for_result(setting_df.iloc[0].to_dict())
            plt.plot(
                setting_df['ratio'],
                setting_df['first_epoch_acc'],
                marker=marker,
                linestyle=style,
                label=method_info['label'],
            )

    plt.title(f'First Epoch Test Accuracy vs. Subset Ratio for {dataset_name}')
    plt.xlabel('Train Subset Ratio')
    plt.ylabel('First Epoch Test Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.xscale('log')
    save_path_acc = os.path.join(filepath, 'first_epoch_acc_vs_ratio.pdf')
    plt.savefig(save_path_acc)
    plt.close()

def plot_best_epoch_performance(results, dataset_name, filepath):
    """
    Plots the best performance (loss and accuracy) against the training subset ratio.
    """
    if not results:
        return

    os.makedirs(filepath, exist_ok=True)
    df = pd.DataFrame(results)
    
    # Extract best epoch data
    df['best_epoch_loss'] = df['test_losses'].apply(lambda x: min(x) if x else None)
    df['best_epoch_acc'] = df['test_accuracies'].apply(lambda x: max(x) if x else None)
    method_labels = (
        df[['method', 'label']]
        .drop_duplicates()
        .sort_values('label')
        .to_dict('records')
    )

    # --- Plot Best Epoch Loss vs. Ratio ---
    plt.figure(figsize=(10, 6))
    for method_info in method_labels:
        setting_df = df[df['method'] == method_info['method']].sort_values('ratio')
        if not setting_df.empty:
            style = _style_for_result(setting_df.iloc[0].to_dict())
            marker = _marker_for_result(setting_df.iloc[0].to_dict())
            plt.plot(
                setting_df['ratio'],
                setting_df['best_epoch_loss'],
                marker=marker,
                linestyle=style,
                label=method_info['label'],
            )

    plt.title(f'Best Epoch Test Loss vs. Subset Ratio for {dataset_name}')
    plt.xlabel('Train Subset Ratio')
    plt.ylabel('Best Epoch Test Loss')
    plt.legend()
    plt.grid(True)
    plt.xscale('log')
    save_path_loss = os.path.join(filepath, 'best_epoch_loss_vs_ratio.pdf')
    plt.savefig(save_path_loss)
    plt.close()

    # --- Plot Best Epoch Accuracy vs. Ratio ---
    plt.figure(figsize=(10, 6))
    for method_info in method_labels:
        setting_df = df[df['method'] == method_info['method']].sort_values('ratio')
        if not setting_df.empty:
            style = _style_for_result(setting_df.iloc[0].to_dict())
            marker = _marker_for_result(setting_df.iloc[0].to_dict())
            plt.plot(
                setting_df['ratio'],
                setting_df['best_epoch_acc'],
                marker=marker,
                linestyle=style,
                label=method_info['label'],
            )

    plt.title(f'Best Epoch Test Accuracy vs. Subset Ratio for {dataset_name}')
    plt.xlabel('Train Subset Ratio')
    plt.ylabel('Best Epoch Test Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.xscale('log')
    save_path_acc = os.path.join(filepath, 'best_epoch_acc_vs_ratio.pdf')
    plt.savefig(save_path_acc)
    plt.close()
