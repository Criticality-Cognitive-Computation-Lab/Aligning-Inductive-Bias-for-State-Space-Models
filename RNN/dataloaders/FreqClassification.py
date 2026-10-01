"""
Binary Frequency Classification Dataset

A simple binary classification dataset where labels are determined entirely by the amplitude
of a specific frequency. Used to test whether a model can align to the "decisive frequency"
of the task.
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

## TODO: CHECK THIS DATASET FOR BUGS
class BinaryFrequencyDataset(Dataset):
    """
    Binary classification dataset where frequency bands determine the label.
    
    Signal composition:
        x(t) = A_target * sin(2π * f_target * t + φ) + Σ A_i * sin(2π * f_i * t + φ_i) + noise
               ↑ Determines label                      ↑ Distractor terms (independent of label)
    
    Decision rule:
        label = 1  if  A_target > threshold
        label = 0  otherwise
    
    Args:
        num_samples (int): Number of samples
        seq_len (int): Sequence length
        target_freq (float): Target frequency that determines the label (Hz)
        distractor_freqs (list): List of distractor frequencies
        threshold (float): Amplitude threshold
        noise_std (float): Noise standard deviation
        seed (int): Random seed
    """
    
    def __init__(self, num_samples=1000, seq_len=100, target_freq=3.0,
                 distractor_freqs=None, threshold=0.5, noise_std=0.1, seed=42):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.target_freq = target_freq
        self.distractor_freqs = distractor_freqs if distractor_freqs is not None else [1.0, 5.0, 7.0]
        self.threshold = threshold
        self.noise_std = noise_std
        self.seed = seed
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        self.X, self.y, self.target_amps = self._generate_data()
    
    def _generate_data(self):
        X_list = []
        y_list = []
        amp_list = []
        
        t = np.linspace(0, 1, self.seq_len)
        
        for i in range(self.num_samples):
            # Class balancing: alternately generate 0 and 1
            label = i % 2
            
            # Target frequency amplitude (determines label)
            if label == 1:
                target_amp = np.random.uniform(self.threshold + 0.1, 1.0)
            else:
                target_amp = np.random.uniform(0.1, self.threshold - 0.1)
            
            # Target frequency component
            phase = np.random.uniform(0, 2 * np.pi)
            signal = target_amp * np.sin(2 * np.pi * self.target_freq * t + phase)
            
            # Distractor frequency components
            for f in self.distractor_freqs:
                amp = np.random.uniform(0.2, 0.8)
                phi = np.random.uniform(0, 2 * np.pi)
                signal += amp * np.sin(2 * np.pi * f * t + phi)
            
            # Noise
            if self.noise_std > 0:
                signal += np.random.normal(0, self.noise_std, self.seq_len)
            
            # Normalize to [-1, 1]
            signal = signal / (np.max(np.abs(signal)) + 1e-8)
            
            X_list.append(signal)
            y_list.append(label)
            amp_list.append(target_amp)
        
        # Shuffle
        idx = np.random.permutation(self.num_samples)
        X_list = [X_list[i] for i in idx]
        y_list = [y_list[i] for i in idx]
        amp_list = [amp_list[i] for i in idx]
        
        X = torch.tensor(np.array(X_list), dtype=torch.float32).unsqueeze(-1)  # (N, L, 1)
        y = torch.tensor(y_list, dtype=torch.long)  # (N,)
        
        return X, y, amp_list
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    
    def get_info(self):
        """Returns frequency characteristics information of the dataset"""
        return {
            'target_freq': self.target_freq,
            'distractor_freqs': self.distractor_freqs,
            'threshold': self.threshold,
            'seq_len': self.seq_len,
            'rule': f'label=1 if A({self.target_freq}Hz) > {self.threshold}'
        }


def get_binary_freq_dataloaders(num_samples=50000, seq_len=256, batch_size=32,  **kwargs):
    """
    Create DataLoaders for the binary frequency classification dataset.
    
    Returns:
        train_loader, test_loader, info
    """
    seed = kwargs.get('seed', 42)
    threshold = kwargs.get('threshold', 0.5)
    distractor_freqs = kwargs.get('distractor_freqs', [1.0, 7.0, 11.0])
    target_freq = kwargs.get('target_freq', 3.0)
    noise_std = kwargs.get('noise_std', 0.1)
    train_ratio = kwargs.get('train_ratio', 0.8)
    train_subset_ratio = kwargs.get('train_subset_ratio', 1.0)
    
    dataset = BinaryFrequencyDataset(
        num_samples=num_samples,
        seq_len=seq_len,
        target_freq=target_freq,
        distractor_freqs=distractor_freqs,
        threshold=threshold,
        noise_std=noise_std,
        seed=seed
    )
    
    train_size = int(train_ratio * len(dataset))
    train_subset_size = int(train_subset_ratio * train_size)
    test_size = len(dataset) - train_size
    
    train_set, test_set = torch.utils.data.random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    train_subset = torch.utils.data.random_split(
        train_set, [train_subset_size, train_size - train_subset_size],
        generator=torch.Generator().manual_seed(seed)
    )[0]
    
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, dataset.get_info()


# ==================== Tests ====================
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import os
    
    os.makedirs('./figs/test_code/dataloader', exist_ok=True)
    
    # Create dataset
    dataset = BinaryFrequencyDataset(
        num_samples=100,
        seq_len=100,
        target_freq=3.0,
        distractor_freqs=[1.0, 5.0, 7.0],
        threshold=0.5,
        noise_std=0.05
    )
    
    print("=" * 50)
    print("Binary Frequency Classification Dataset")
    print("=" * 50)
    print(f"Dataset info: {dataset.get_info()}")
    print(f"X shape: {dataset.X.shape}")
    print(f"y shape: {dataset.y.shape}")
    print(f"Label distribution: 0={sum(dataset.y==0).item()}, 1={sum(dataset.y==1).item()}")
    
    # Visualization
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    
    # Find 4 samples with label=0 and 4 with label=1
    idx_0 = [i for i in range(len(dataset)) if dataset.y[i] == 0][:4]
    idx_1 = [i for i in range(len(dataset)) if dataset.y[i] == 1][:4]
    
    for col, i in enumerate(idx_0):
        x, label = dataset[i]
        axes[0, col].plot(x.squeeze().numpy(), 'b-')
        axes[0, col].set_title(f'Label=0, A(3Hz)={dataset.target_amps[i]:.2f}')
        axes[0, col].set_xlabel('Time step')
        axes[0, col].grid(True, alpha=0.3)
    
    for col, i in enumerate(idx_1):
        x, label = dataset[i]
        axes[1, col].plot(x.squeeze().numpy(), 'r-')
        axes[1, col].set_title(f'Label=1, A(3Hz)={dataset.target_amps[i]:.2f}')
        axes[1, col].set_xlabel('Time step')
        axes[1, col].grid(True, alpha=0.3)
    
    plt.suptitle(f'Binary Frequency Dataset\nTarget: {dataset.target_freq}Hz, Distractors: {dataset.distractor_freqs}', fontsize=12)
    plt.tight_layout()
    plt.savefig('./figs/test_code/dataloader/binary_freq_dataset.png', dpi=150)
    print(f"\nImage saved: ./figs/test_code/dataloader/binary_freq_dataset.png")
    
    # Test DataLoader
    print("\n" + "=" * 50)
    print("DataLoader Test")
    print("=" * 50)
    train_loader, test_loader, info = get_binary_freq_dataloaders(
        num_samples=500, batch_size=32, target_freq=3.0
    )
    print(f"Info: {info}")
    print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")
    
    X_batch, y_batch = next(iter(train_loader))
    device = X_batch.device
    print(f"Batch X: {X_batch.shape}, Batch y: {y_batch.shape}")
    
    # Calculate C_uy = 1/N Σ u(t) y(t) (y converted to one-hot)
    C_uy = torch.zeros(dataset.seq_len, 2, device=device)
    for X_batch, y_batch in train_loader:
        y_onehot = torch.zeros(y_batch.size(0), 2, device=device)
        y_onehot.scatter_(1, y_batch.unsqueeze(1), 1)
        C_uy += torch.einsum('nlc,nk->lc', X_batch, y_onehot)
    
    C_uy /= len(train_loader.dataset)
    C_uy_fft = torch.fft.rfft(C_uy.squeeze(1), dim=0)
    # Plot fft magnitude
    plt.figure(figsize=(8, 4))
    freqs = torch.fft.rfftfreq(dataset.seq_len, d=1.0/dataset.seq_len)
    plt.plot(freqs.numpy(), torch.abs(C_uy_fft[:,0]).numpy(), 'b-', label='Class 0')
    plt.plot(freqs.numpy(), torch.abs(C_uy_fft[:,1]).numpy(), 'r--', label='Class 1')
    plt.title('Cross-correlation FFT Magnitude C_uy')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('./figs/test_code/dataloader/binary_freq_Cuy_fft.png', dpi=150)
    print(f"\nImage saved: ./figs/test_code/dataloader/binary_freq_Cuy_fft.png")