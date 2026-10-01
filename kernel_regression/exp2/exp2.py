import torch
import numpy as np
import scipy
import math
import torchvision
from tqdm import tqdm
from scipy.optimize import root_scalar
import matplotlib.pyplot as plt
import seaborn
import torch.nn.functional as F
import matplotlib as mpl
from find_s4d import find_s4d
from cifar_dataset import load_and_process_cifar10
import argparse
import os
# ==========================================================================================
# 1. SETUP: DEVICE AND PRECISION
# ==========================================================================================
# Use GPU if available, otherwise fallback to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {device} ---")

# Use double precision for higher numerical accuracy in all calculations
torch.set_default_dtype(torch.float32)

# Plotting Style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['font.size'] = 32
plt.rcParams['axes.titlesize'] = plt.rcParams['legend.fontsize']
plt.rcParams["legend.frameon"] = True        
plt.rcParams["legend.framealpha"] = 0.7       
plt.rcParams["legend.facecolor"] = "white"   
plt.rcParams["legend.edgecolor"] = "black"   
plt.rcParams["legend.fancybox"] = True
plt.rcParams["legend.fontsize"] = 20
plt.rcParams["legend.loc"] = "best"          
mpl.rcParams['lines.linewidth'] = 2.0    # 默认线宽
mpl.rcParams['lines.markersize'] = 8.0
# ==========================================================================================
# 2. UTILS: PYTORCH IMPLEMENTATION
# (Functions from utils1.py converted to PyTorch)
# ==========================================================================================

def ssm_toeplitz_kernel(X, Xp, Tk):
    """Calculates the SSM-Toeplitz kernel gram matrix using PyTorch."""
    L = X.shape[1]
    U1 = X.T
    U2 = Xp.T
    Out1 = Tk @ U1
    Out2 = Tk @ U2
    gram_matrix = (1 / L) * (Out1.T @ Out2)
    return gram_matrix

def robust_pca_whitening(data_matrix, k=None, epsilon=1e-8):
    """Conduct robust PCA whitening on the input data matrix using PyTorch."""
    # Step 1: Data Centering
    mean_vector = torch.mean(data_matrix, dim=1, keepdim=True)
    centered_data = data_matrix - mean_vector

    # Step 2: Compute Covariance Matrix
    # PyTorch's cov function expects [features, samples]
    cov_matrix = torch.cov(centered_data)

    # Step 3: Eigen Decomposition
    eig_vals, eig_vecs = torch.linalg.eigh(cov_matrix)
    
    # Truncate based on k
    if k is not None:
        eig_vals = eig_vals[-k:]
        eig_vecs = eig_vecs[:, -k:]

    # Step 4: Construct Whitening Matrix
    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(eig_vals + epsilon))
    whitening_matrix = D_inv_sqrt @ eig_vecs.T

    # Step 5: Apply Whitening Transformation
    whitened_data = whitening_matrix @ centered_data
    
    return whitened_data, whitening_matrix, mean_vector

def matrix_power(mat, power):
    """Computes mat^power for a symmetric matrix on GPU using eigendecomposition."""
    eigenvalues, eigenvectors = torch.linalg.eigh(mat)
    # Clamp eigenvalues to avoid issues with small negative numbers from numerical error
    eigenvalues = torch.clamp(eigenvalues, min=0)
    powered_eigenvalues = eigenvalues.pow(power)
    return eigenvectors @ torch.diag(powered_eigenvalues) @ eigenvectors.T
    
# NOTE: Kappa/Gamma functions use SciPy solver, so they work with NumPy arrays.
# Data will be moved to CPU for this specific calculation.
def kappa_fn(kappa, *args):
    (p, lamb, spectrum, degens) = args
    return kappa - lamb - kappa * np.sum(spectrum*degens/(p*spectrum + kappa))

def kappa_fn_derivative(kappa, *args):
    (p, lamb, spectrum, degens) = args
    den = p*spectrum + kappa
    return 1 - np.sum(spectrum*degens/den) + kappa*np.sum(spectrum*degens/(den**2))

def solve_kappa(pvals, lamb, spectrum, degens=None):
    if degens is None:
      degens = np.ones(len(spectrum))
    
    sols = np.zeros(len(pvals))
    for i, p in enumerate(pvals):
        args = (p, lamb, spectrum, degens)
        sol = root_scalar(kappa_fn, x0=p*np.amax(spectrum), args=args, 
                          fprime=kappa_fn_derivative, method='newton')
        sols[i] = sol.root
    return sols

def gamma_fn(p, kappa, spectrum, degens=None):
    if degens is None:
        degens = torch.ones(len(spectrum), device=spectrum.device)
    return p * degens * spectrum**2 / (kappa + spectrum*p)**2

def init_ssm_param(N, L, device):
    """Create a random SSM and its corresponding Toeplitz matrix using PyTorch."""
    B = np.random.randn(N, 1)
    C = np.random.randn(1, N)
    dt = np.random.rand() * 0.1 + 0.001
    Q = np.random.randn(N, N)
    A = -Q @ Q.T - 1e-3 * np.eye(N)
    I_n = np.eye(N)
    A_d = scipy.linalg.expm(A * dt)
    A_inv = np.linalg.inv(A)
    B_d = A_inv @ (A_d - I_n) @ B
    C_d = C
    
    kernel_vals = np.zeros(L)
    A_d_power_n = np.eye(N)
    for i in tqdm(range(L), desc="Calculating SSM Kernel"):
        kernel_vals[i] = (C_d @ A_d_power_n @ B_d).item()
        A_d_power_n = A_d_power_n @ A_d
    
    col = kernel_vals
    row = np.zeros(L)
    row[0] = kernel_vals[0]
    Tk = scipy.linalg.toeplitz(col, row)
    return torch.tensor(Tk, device=device, dtype=torch.float32)

def plot_results(pvals, all_error_exp, all_error_std, all_error_theory, all_Ck, lamb, noise_std, SEQ_L, more_config, init):
    """Original plotting function, takes NumPy arrays as input."""
    fig, axs = plt.subplots(len(lamb), len(noise_std), figsize=(8 * len(noise_std), 6 * len(lamb)), constrained_layout=True)
    axs = np.array(axs).reshape(len(lamb), len(noise_std))
    colors = [
        'red', 'green', 'blue', 'cyan', 'magenta', 'yellow',
        'black', 'orange', 'purple', 'brown', 'pink', 'gray'
        ]
    markers = ['o', 's', 'D', '^', 'v', '<', '>', 'p', '*', 'h', 'H', '+', 'x', '|', '_']
    for j, reg in enumerate(lamb):
        for k, noise in enumerate(noise_std):
            ax = axs[j, k]
            exp_labeled = False
            theory_labeled = False
            for idx in all_error_exp.keys():
                color = colors[idx % len(colors)]
                marker = markers[idx % len(markers)]
                ax.errorbar(
                    pvals, all_error_exp[idx][j, k], all_error_std[idx][j, k],
                    fmt=marker, color=color, label='Exp.' if not exp_labeled else '_nolegend_'
                )
                exp_labeled = True
                if all_error_theory[idx] is not None:
                    ax.plot(
                        np.logspace(np.log10(pvals[0])-0.1, np.log10(pvals[-1])+0.1, 100),
                        all_error_theory[idx][j, k],
                        color=color,
                        label='Theory' if not theory_labeled else '_nolegend_',
                    )
                    theory_labeled = True
            ax.set_xlabel(r'$P$ (Number of Samples)')
            ax.set_ylabel(r'$E_g$')
            ax.set_title(r'$E_g$ ($\lambda$=%.1e, $\sigma^2$=%.3f)' % (reg, noise**2)) if (init == 'mid' and more_config == False) else ax.set_title(r'$E_g$ ($\lambda$=%.1e, $\sigma^2$=%.3f)' % (reg, noise**2))
            ax.set_xscale('log');  ax.grid(True, which="both", ls="--")
            ax.set_yscale('log')
            ax.legend(loc='lower left')
    #plt.tight_layout()
    plt.savefig(f'./{data_name}/all_learning_curves_all.pdf') if more_config else plt.savefig(f'./{data_name}/all_learning_curves.pdf')
    plt.close(fig)
    
    plt.figure(figsize=(8, 6), constrained_layout=True)
    for idx in all_Ck.keys():
        label = labels_to_plot[idx]
        plt.plot(all_Ck[idx][:1000], label='Exp. ' + label, color=colors[idx % len(colors)])
    plt.xlabel(r'Index $\rho$'); plt.ylabel(r'$C(\rho)$')
    plt.title(r'Cumulative Power $C(\rho)$') if init == 'mid' else plt.title(r'Cumulative Power $C(\rho)$')
    plt.legend(); plt.savefig(f'./{data_name}/all_Ck_vs_k.pdf'); plt.close()

# ==========================================================================================
# 3. EXPERIMENT CLASSES: PYTORCH IMPLEMENTATION
# ==========================================================================================
class DataSet():
  def __init__(self, name, subset_size, dim, device, no_whiten=False):
    self.name = name
    self.subset_size = subset_size 
    self.device = device
    self.no_whiten = no_whiten
    self.whiten = False
    if name == 'mnist':
      self.total_size = 60000
      self.num_classes = 10
      if dim != 784 and not self.no_whiten: self.whiten = True
      self.dim = dim
    elif name == 'cifar':
      self.total_size = 50000
      self.num_classes = 10
      if dim != 3072 and not self.no_whiten: self.whiten = True
      self.dim = dim
    elif 'synthetic' in self.name:
      self.total_size = subset_size
      self.num_classes = 1
      self.dim = dim
    else: raise Exception('Only MNIST, CIFAR10, and synthetic datasets are configured for this script')

    self.subset_inds = torch.randperm(self.total_size, device=self.device)[:subset_size]
    self.all_data = torch.zeros((self.total_size, self.dim), device=self.device)
    self.all_labels = torch.zeros((self.total_size, self.num_classes), device=self.device)

  def process_data(self, input_tensor, label_tensor):
    if self.name == 'mnist':
      image = input_tensor.reshape(-1, 28*28).to(self.device)
      if self.whiten:
          image = robust_pca_whitening(image.T, self.dim)[0].T
      else:
          image = (image - 0.1307) / 0.3081
          print('Data normalized with MNIST mean/std')
      label = F.one_hot(label_tensor, self.num_classes).to(self.device).to(torch.float32)
      return {'input': image, 'label': label} 
    elif 'synthetic' in self.name:
      dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True)
      images = dataset.data.to(dtype=torch.float32) / 255.0
      images = images.reshape(-1, 28*28).to(self.device)
      U = images - torch.mean(images, dim=0, keepdim=True)
      t = torch.linspace(0, 1, self.dim)
      if self.name == 'synthetic_low':
        # Use a relatively low frequency, e.g., 20 Hz.
        low_freq_pattern = (torch.cos(2 * torch.pi * 20 * t)+torch.cos(2 * torch.pi * 40 * t)).unsqueeze(1).to(self.device)
        low_freq_pattern = F.normalize(low_freq_pattern, p=2, dim=0)
        # 2. Create new synthetic labels
        Y = U @ (low_freq_pattern)
      elif self.name == 'synthetic_high':
        high_freq_pattern = (torch.cos(2 * torch.pi * 300 * t)+torch.sin(2 * torch.pi * 350 * t)\
          ).unsqueeze(1).to(self.device)
        high_freq_pattern = F.normalize(high_freq_pattern, p=2, dim=0)
        Y = U @ (high_freq_pattern)
      return {'input': U, 'label': Y}
    

  def download_and_process(self):
    if self.name == 'mnist':
      train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True)
      images = train_dataset.data.to(dtype=torch.float32) / 255.0
      labels = train_dataset.targets
      processed_data = self.process_data(images, labels)
      self.all_data, self.all_labels = processed_data['input'], processed_data['label']
    elif self.name == 'cifar':
      processed_data = load_and_process_cifar10(dim=self.dim, device=self.device, whiten=self.whiten)
      self.all_data, self.all_labels = processed_data['input'], processed_data['label']
    elif 'synthetic' in self.name:
      self.all_data, self.all_labels = self.process_data(None, None)['input'], self.process_data(None, None)['label']


  
  def get_subset(self):
    train_sub = self.all_data[self.subset_inds,:]
    labels_sub = self.all_labels[self.subset_inds,:]
    if self.whiten:
      train_sub = robust_pca_whitening(train_sub.T, self.dim)[0].T
    return (train_sub, labels_sub)

class Theory_SSM():
  def __init__(self, expt, Tk):
    self.expt = expt
    self.Tk = Tk
    self.lamb = expt.lamb
    self.label_dim = expt.dataset.num_classes
    self.device = Tk.device
    self.results = []
  
  def get_spectrum_vecs(self, subset_size):
    X, y = self.expt.dataset.get_subset()
    K = ssm_toeplitz_kernel(X, X, self.Tk) / subset_size
    
    spectrum, vecs = torch.linalg.eigh(K)
    inds = torch.argsort(spectrum, descending=True)
    spectrum = torch.abs(spectrum[inds])
    vecs = vecs[:, inds] * math.sqrt(subset_size)
    coeffs = vecs.T @ y / subset_size
    weight_sq = torch.sum(coeffs**2, dim=1)
  
    spectrum_cpu = spectrum.cpu().numpy()
    weight_sq_cpu = weight_sq.cpu().numpy()
    Ck = torch.cumsum(weight_sq, dim=0)
    Ck_cpu = (Ck / Ck[-1]).cpu().numpy()

    self.results = [{'spectrum': spectrum_cpu, 'weight_sq': weight_sq_cpu, 'Ck': Ck_cpu}]
    return self.results
  
  def theory_learning_curves(self, pvals):
    all_errs = np.zeros((len(self.lamb), len(self.expt.noise_std), len(pvals)))
    r = self.results[0]
    spectrum_np = r['spectrum']
    weight_sum_np = r['weight_sq']

    for j, reg in enumerate(self.lamb):
      kappa_vals = solve_kappa(pvals, reg, spectrum_np)
      gamma_vals = np.array([gamma_fn(pvals[i], kappa_vals[i], torch.from_numpy(spectrum_np)).numpy().sum() for i in range(len(pvals))])
      
      prefactor = kappa_vals**2 / (1 - gamma_vals)
      noiseless = np.zeros(len(pvals))
      for l, p in enumerate(pvals):
        noiseless[l] = prefactor[l] * np.sum(weight_sum_np / (p*spectrum_np + kappa_vals[l])**2)
      
      for k, noise in enumerate(self.expt.noise_std):
        noise_error = (noise**2 * self.label_dim) * gamma_vals / (1 - gamma_vals)
        all_errs[j, k] = noiseless + noise_error
        
    return all_errs
  
def ssm_regression(X, y, noise_std, pvals, Tk, lamb, num_avg):
    errs = torch.zeros((num_avg, len(pvals)), device=X.device)
    
    X, y, Tk = X.to(torch.float32), y.to(torch.float32), Tk.to(torch.float32)
    Xtest, ytest = X, y
    for i, p in enumerate(tqdm(pvals, desc=f"Regressing p={min(pvals)}-{max(pvals)}")):
        for j in range(num_avg):
            shuff_inds = torch.randperm(len(y), device=X.device)[:p]
            Xtrain, ytrain_noiseless = X[shuff_inds,:], y[shuff_inds,:]
            ytrain = ytrain_noiseless + torch.randn_like(ytrain_noiseless) * noise_std

            K = ssm_toeplitz_kernel(Xtrain, Xtrain, Tk)
            A = K + lamb * torch.eye(p, device=X.device)
            # Use stable torch.linalg.solve instead of inv()
            alpha = torch.linalg.solve(A, ytrain)

            Ktest_hat = ssm_toeplitz_kernel(Xtest, Xtrain, Tk)
            yhat = Ktest_hat @ alpha
            errs[j,i] = torch.sum((yhat - ytest)**2) / ytest.numel()
    errs_std = errs.std(dim=0).cpu().numpy()
    errs_mean = errs.mean(dim=0).cpu().numpy()
    return errs_mean, errs_std

class Experiment():
  def __init__(self, dataset, num_repeats, pvals, noise_std, lamb, Tk):
    self.dataset = dataset
    self.num_repeats = num_repeats
    self.pvals = pvals
    self.noise_std = noise_std
    self.lamb = lamb
    self.Tk = Tk

  def SSM_train(self):
    dataset_subset = self.dataset.get_subset()
    all_errs = np.zeros((len(self.lamb), len(self.noise_std), len(self.pvals)))
    all_stds = np.zeros((len(self.lamb), len(self.noise_std), len(self.pvals)))
    
    for j, reg in enumerate(self.lamb):
        for k, noise in enumerate(self.noise_std):
          print(f'******** lamb: {reg:.2e}, noise: {noise:.2e} ************')
          errs, stds = ssm_regression(*dataset_subset, noise, self.pvals, self.Tk, reg, self.num_repeats)
          all_errs[j,k], all_stds[j,k] = errs, stds
          torch.cuda.empty_cache()
    return all_errs, all_stds

# ==========================================================================================
# 4. MAIN EXECUTION SCRIPT
# ==========================================================================================
@torch.no_grad()
def main(data, SSM_N, SEQ_L, subset_size, num_repeats, pvals, lamb, noise_std, seed, Tk, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    pval_min, pval_max = pvals[0], pvals[-1]
    ptheory = np.logspace(np.log10(pval_min)-0.1, np.log10(pval_max)+0.1, 100)

    print("Initializing Dataset...")
    if data is None:
      data = DataSet('mnist', subset_size, dim=SEQ_L, device=device)
      data.download_and_process()
    else: data = data
    print("\nInitializing SSM Kernel's Toeplitz Matrix...")
    Tk = init_ssm_param(N=SSM_N, L=SEQ_L, device=device) if Tk is None else Tk.to(device)
    print("\nStarting Experimental Regression...")
    ssm_expt = Experiment(data, num_repeats, pvals, noise_std, lamb, Tk)
    errs_exp, stds_exp = ssm_expt.SSM_train()
    
    print("\nStarting Theoretical Calculation...")
    t = Theory_SSM(ssm_expt, Tk)
    results = t.get_spectrum_vecs(subset_size)
    errs_theory_total = t.theory_learning_curves(ptheory)
    errs_theory = errs_theory_total / data.num_classes

    return errs_exp, stds_exp, errs_theory, results[0]['Ck']

if __name__ == '__main__':
  
    args = argparse.ArgumentParser()
    args.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    args.add_argument('--dataset', type=str, default='synthetic_high', choices=['mnist', 'cifar', 'synthetic_high', 'synthetic_low'], help='Dataset to use')
    args.add_argument('--subset_size', type=int, default=10000, help='Subset size')
    args.add_argument('--N', type=int, default=40, help='SSM state size')
    args.add_argument('--L', type=int, default=784, help='Input dimension')
    args.add_argument('--num_repeats', type=int, default=50, help='Number of repeats for experiments')
    args.add_argument('--init', type=str, default='mid', help='Initialization Preferences', choices=['mid', 'low', 'high'])
    args.add_argument('--more_config', action='store_true', help='Use more configurations for lamb and noise')
    args.add_argument('--no_whiten', action='store_true', help='Disable PCA whitening when reducing image features')
    args = args.parse_args()
    SEED = args.seed
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    SSM_N = args.N
    SEQ_L = args.L
    subset_size = args.subset_size
    num_repeats = args.num_repeats    

    print('-'*20 + ' Configurations '+'-'*20)
    for arg, value in vars(args).items():
      print(f"{arg}: {value}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lamb = [1e-1, 1e-2, 1e-3] if args.more_config else [0.01]
    noise_std = [0.0, 0.05, 0.1] if args.more_config else [0.0]
    iterations = [20, 100, 200] if 'synthetic' in args.dataset else [20, 100, 1000]
    pvals = np.logspace(np.log10(10), np.log10(9000)-0.1, 15).astype('int')
    if args.init == 'mid':
      init_params = {
          'C': torch.randn(SSM_N, dtype=torch.cfloat).to(device),
          'Delta': torch.tensor(2/SSM_N).to(device),
          'log_A_real': torch.log(0.5 * torch.ones(SSM_N)).to(device),
          'A_imag': math.pi * torch.arange(SSM_N).to(device)
      }
    elif args.init == 'low':
      init_params = {
          'C': torch.randn(SSM_N, dtype=torch.cfloat).to(device),
          'Delta': torch.tensor(0.5/SSM_N).to(device),
          'log_A_real': torch.log(0.5 * torch.ones(SSM_N)).to(device),
          'A_imag': math.pi * torch.arange(SSM_N).to(device)
      }
    elif args.init == 'high':
      init_params = {
          'C': torch.randn(SSM_N, dtype=torch.cfloat).to(device),
          'Delta': torch.tensor(1/SSM_N).to(device),
          'log_A_real': torch.log(0.5 * torch.ones(SSM_N)).to(device),
          'A_imag': math.pi * torch.arange(SSM_N, 2 * SSM_N).to(device)
      }
    
    print("Initializing Dataset...")

    global data_name
    data_name = args.dataset    
    data = DataSet(data_name, subset_size, dim=SEQ_L, device=device, no_whiten=args.no_whiten)
    data_name = data_name + '_' + args.init
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(current_dir, data_name)
    os.makedirs(save_dir, exist_ok=True)
    data.download_and_process()
    global labels_to_plot
    labels_to_plot = ['Origin Init.', 'Peak Init.'] + [f'Iter. {i}' for i in iterations]
    ssm_result, fft_to_plot, losses = find_s4d(
        U_data=data.get_subset()[0],
        Y_data=data.get_subset()[1],
        seq_len=SEQ_L,
        state_size=SSM_N,
        num_iterations=iterations,
        init_ssm_params=init_params,
        learning_rate=0.01,
        device=device,
    )
    print(losses, iterations)
    # Plot fft of the target frequency response and ssm frequency response of all epochs
    plt.figure(figsize=(8, 6), constrained_layout=True)
    colors = [
        'red', 'green', 'blue', 'cyan', 'magenta', 'yellow',
        'orange', 'purple', 'brown', 'pink', 'gray'
        ]
    plt.plot(fft_to_plot[1], label=f'Raw Init. (Loss={losses[0]:.1e})', color=colors[0], alpha=0.7)
    plt.plot(fft_to_plot[2], label=f'Peak Init. (Loss={losses[1]:.1e})', color=colors[1], alpha=0.7)
    for i in range(len(iterations)):
      if i == len(iterations)-1:
        plt.plot(fft_to_plot[i+3], label=f'Iter. {iterations[i]} (Loss={losses[i+2]:.1e})', color=colors[i+2], linewidth=2)
      else:
        plt.plot(fft_to_plot[i+3], label=f'Iter. {iterations[i]} (Loss={losses[i+2]:.1e})', color=colors[i+2], alpha=0.3)
      #plt.plot(fft_to_plot[i+3], label=f'Iter {iterations[i]}', color=colors[i+2])
    plt.plot(fft_to_plot[0], label='Target', color='black', linestyle='--', alpha=0.7)
    plt.xlabel('Frequency'); plt.ylabel('Magnitude')
    plt.title('Spectrum') if args.init == 'mid' else plt.title('Spectrum')
    plt.legend(); plt.savefig(f'./{data_name}/all_spectra.pdf'); plt.close()
    # standalone task spectrum plot
    plt.figure(figsize=(10, 6), constrained_layout=True)
    plt.plot(fft_to_plot[1], label='Model (Raw Init.)')
    plt.plot(fft_to_plot[2], label='Model (Peak Init.)')
    plt.plot(fft_to_plot[-1], label='Model (Final)')
    plt.plot(fft_to_plot[0], label='Target', color='black', linestyle='--')
    plt.xlabel('Frequency'); plt.ylabel('Magnitude'); plt.title('Spectrum')
    plt.legend(); plt.savefig(f'./{data_name}/target_spectrum.svg'); plt.close()
    Tks = [params['Tk'] for params in ssm_result]

    all_error_exp = {}
    all_error_std = {}
    all_error_theory = {}
    all_Ck = {}
    for idx, Tk in enumerate(Tks):
        all_error_exp[idx], all_error_std[idx], all_error_theory[idx], all_Ck[idx] \
            = main(data=data, SSM_N=SSM_N, SEQ_L=SEQ_L, subset_size=subset_size, num_repeats=num_repeats,
             pvals=pvals, lamb=lamb, noise_std=noise_std, Tk=Tk, seed=SEED, device=device)

    print("\n--- Plotting Final Results ---")
    plot_results(pvals, all_error_exp, all_error_std, all_error_theory, all_Ck, lamb, noise_std, SEQ_L, args.more_config, args.init)
    print("--- Experiment Complete ---")
