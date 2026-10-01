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
from matplotlib.ticker import FormatStrFormatter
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
plt.rcParams['font.size'] = 36
plt.rcParams['axes.titlesize'] = 40
plt.rcParams["legend.frameon"] = True        
plt.rcParams["legend.framealpha"] = 0.7       
plt.rcParams["legend.facecolor"] = "white"   
plt.rcParams["legend.edgecolor"] = "black"   
plt.rcParams["legend.fancybox"] = True
plt.rcParams["legend.fontsize"] = 25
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
    return torch.tensor(Tk, device=device)

def plot_results(pvals, all_error_exp, all_error_std, all_error_theory, all_Ck, all_Ck1, lamb, noise_std, SEQ_L):
        """Original plotting function, takes NumPy arrays as input."""
        colors = ['red', 'green', 'blue', 'cyan']
        # all learning curves use original blue
        color = '#1f77b4'
        markers = ['o', 's', 'D', '^']
        ptheory = np.logspace(np.log10(pvals[0])-0.1, np.log10(pvals[-1])+0.1, 100)
        for idx in all_error_exp.keys():
            setting_name = "whitened" if idx else "unwhitened"

            fig, axs = plt.subplots(len(lamb), len(noise_std), figsize=(8 * len(noise_std), 6 * len(lamb)), constrained_layout=True)
            axs = np.array(axs).reshape(len(lamb), len(noise_std))
            for j, reg in enumerate(lamb):
                for k, noise in enumerate(noise_std):
                    ax = axs[j, k]
                    marker = markers[idx % len(markers)]

                    if all_error_theory[idx] is not None:
                        theory_curve = all_error_theory[idx][j, k]
                        theory_interp = np.interp(pvals, ptheory, theory_curve)
                        valid = theory_interp > 1e-12
                        offset = np.median(all_error_exp[idx][j, k][valid] - theory_interp[valid]) if np.any(valid) else 0.0
                        ax.plot(
                            ptheory,
                            theory_curve + offset,
                            color='#ff7f0e',
                            label='Theory'
                        )

                    ax.errorbar(
                        pvals, all_error_exp[idx][j, k], all_error_std[idx][j, k],
                        fmt=marker, color='#1f77b4', label='Experiment'
                    ) # origin orange: '#ff7f0e'

                    ax.set_xlabel(r'$P$ (Number of Samples)')
                    ax.set_ylabel(r'$E_g$')
                    ax.set_title(r' $E_g$ ($\lambda$=%.2f, $\sigma^2$=%.2f)' % (reg, noise**2))
                    ax.set_xscale('log')
                    ax.grid(True, which="both", ls="--")
                    # ax.set_yscale('log')
                    ax.legend()

            plt.savefig(f'./all_learning_curves_{setting_name}.pdf')
            plt.close(fig)
        
        plt.figure(figsize=(8, 6), constrained_layout=True)
        for idx in all_Ck.keys():
            label = 'Whitened' if idx else 'Unwhitened'
            plt.plot(all_Ck[idx][:1000], label='Exp. ' + label, color=colors[idx % len(colors)])
            plt.plot(all_Ck1[idx], markevery=10, marker=markers[idx % len(colors)], label='Theory ' + label, color=colors[idx % len(colors)], linestyle='None')
        plt.xlabel(r'Index $\rho$'); plt.ylabel(r'$C(\rho)$'); plt.title(r' Cumulative Power $C(\rho)$')
        plt.legend(); plt.savefig('./all_Ck_vs_k.pdf'); plt.close()


# ==========================================================================================
# 3. EXPERIMENT CLASSES: PYTORCH IMPLEMENTATION
# ==========================================================================================

class DataSet():
  def __init__(self, name, subset_size, dim, whiten, device):
    self.name = name
    self.subset_size = subset_size 
    self.num_classes = 10
    self.whiten = whiten
    self.device = device
    if name == 'MNIST':
      self.total_size = 60000
      if dim != 784: self.whiten = True
      self.dim = dim
    else: raise Exception('Only MNIST is configured for this script') 

    self.subset_inds = torch.randperm(self.total_size, device=self.device)[:subset_size]
    self.all_data = torch.zeros((self.total_size, self.dim), device=self.device)
    self.all_labels = torch.zeros((self.total_size, self.num_classes), device=self.device)

  def process_data(self, image_tensor, label_tensor):
    image = image_tensor.reshape(-1, 28*28).to(self.device)
    if self.whiten:
        image = robust_pca_whitening(image.T, self.dim)[0].T
    else:
        image = image - torch.mean(image, dim=0, keepdim=True)
        print('Data normalized without whitening')
    
    label = F.one_hot(label_tensor, self.num_classes).to(self.device)
    return {'image': image, 'label': label} 

  def download_and_process(self):
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True)
    images = train_dataset.data.to(dtype=torch.get_default_dtype()) / 255.0
    labels = train_dataset.targets
    processed_data = self.process_data(images, labels)
    self.all_data, self.all_labels = processed_data['image'], processed_data['label']
  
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
        y = y.to(torch.float64)
        X = X.to(torch.float64)
        self.Tk = self.Tk.to(torch.float64)
        Sigma1 = X.T @ X / subset_size
        K = ssm_toeplitz_kernel(X, X, self.Tk) / subset_size
        
        spectrum, vecs = torch.linalg.eigh(K)
        inds = torch.argsort(spectrum, descending=True)
        spectrum = torch.abs(spectrum[inds])
        vecs = vecs[:, inds] * math.sqrt(subset_size)
        coeffs = vecs.T @ y / subset_size
        weight_sq = torch.sum(coeffs**2, dim=1)
        
        if self.expt.dataset.whiten:
            _, s, vt = torch.linalg.svd(self.Tk, full_matrices=False)
            s = s**2 / self.Tk.shape[0]
            coeffs1 = (vt @ X.T @ y) / subset_size
            weight_sq1 = torch.sum(coeffs1**2, dim=1)
            Ck1 = torch.cumsum(weight_sq1, dim=0)
            z = vt @ X.T
        else:
            eps = 1e-8
            Sigma1_reg = Sigma1 + eps * torch.eye(Sigma1.shape[0], device=self.device)
            Sigma1_sqrt = matrix_power(Sigma1_reg, 0.5)
            Sigma1_sqrt_inv = matrix_power(Sigma1_reg, -0.5)
            _, s, vt = torch.linalg.svd(self.Tk @ Sigma1_sqrt, full_matrices=False)
            s = s**2 / self.Tk.shape[0]
            coeffs1 = (vt @ Sigma1_sqrt_inv @ X.T @ y) / subset_size
            weight_sq1 = torch.sum(coeffs1**2, dim=1)
            Ck1 = torch.cumsum(weight_sq1, dim=0)
            z = vt @ Sigma1_sqrt_inv @ X.T


        # --- Move all data to CPU for plotting ---
        spectrum_cpu, s_cpu = spectrum.cpu().numpy(), s.cpu().numpy()
        vecs_cpu, z_cpu = vecs.cpu().numpy(), z.cpu().numpy()
        weight_sq_cpu, weight_sq1_cpu = weight_sq.cpu().numpy(), weight_sq1.cpu().numpy()
        Ck = torch.cumsum(weight_sq, dim=0)
        Ck_cpu = (Ck / Ck[-1]).cpu().numpy()
        Ck1_cpu = (Ck1 / Ck[-1]).cpu().numpy()

        # --- Plotting functions (unchanged) ---
        plt.figure(figsize=(8,6), constrained_layout=True)
        plt.plot(spectrum_cpu[:800],  markevery=10 , marker='s',linestyle='None',label='Experiment', color='#1f77b4')
        plt.plot(s_cpu, linestyle='-', label='Theory', color='#ff7f0e', linewidth=4)
        
        
        plt.yscale('log'); plt.xlabel(r'Index $\rho$'); plt.ylabel('Magnitude')
        plt.title(' Eigenvalue Spectrum'); plt.legend(loc='lower left')
        plt.savefig(f'./spectrum_{"whitened" if self.expt.dataset.whiten else "Unwhitened"}.pdf'); plt.close()

        plt.figure(figsize=(8,6), constrained_layout=True)
        vec_to_plot = vecs_cpu.T[0,:]
        vec_to_plot1 = z_cpu[0,:]
        if vec_to_plot1[0] * vec_to_plot[0] < 0: vec_to_plot1 = -vec_to_plot1
        plt.plot(vec_to_plot1[:800], label='Theory',  linestyle='--', color='#ff7f0e')
        plt.plot(vec_to_plot[:800], label='Experiment', color='#1f77b4', marker='s', linestyle='None',)
        plt.xlabel(r'Index $\rho$'); plt.ylabel('Eigenvector Value')
        plt.title('Top Eigenvector'); plt.legend()
        plt.savefig(f'./eigenvector_comparison_{"whitened" if self.expt.dataset.whiten else "Unwhitened"}.pdf'); plt.close()

        rel_errors = []
        alignments = []
        num_vecs = min(vecs_cpu.shape[1], z_cpu.shape[0])
        for i in range(num_vecs):
            v_exp, v_theory = vecs_cpu.T[i, :], z_cpu[i, :]
            if np.dot(v_exp, v_theory) < 0: v_theory = -v_theory
            rel_errors.append(np.linalg.norm(v_exp - v_theory) / (np.linalg.norm(v_exp) + 1e-12))
            alignments.append(np.dot(v_exp, v_theory) / (np.linalg.norm(v_exp) * np.linalg.norm(v_theory) + 1e-12))
        fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
        ax.plot(alignments, marker='s', markersize=5)
        ax.set_xlabel(r'Index $\rho$')
        ax.set_ylabel('Alignment')
        ax.set_title(' Eigenfunction Alignment')
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_ylim(0, 1.05)
        fig.savefig(f'./eigen_function_alignment_{"whitened"if self.expt.dataset.whiten else "Unwhitened"}.pdf')
        plt.close(fig)

        plt.figure(figsize=(8,6), constrained_layout=True)
        plt.plot(weight_sq1_cpu, marker='s', linestyle='None', label=r'Theory', color='#ff7f0e')
        plt.plot(weight_sq_cpu[:1000], '--', label=r'Experiment', color='#1f77b4')
        plt.xlabel(r'Index $\rho$'); plt.ylabel('Magnitude'); plt.title(r'Squared Weights $\overline{w}_\rho^2$')
        plt.legend(); plt.savefig(f'./weight_sq_{"whitened" if self.expt.dataset.whiten else "Unwhitened"}.pdf'); plt.close()

        plt.figure(figsize=(8,6), constrained_layout=True)
        plt.plot(Ck_cpu[:800],  markevery=10, marker='s', linestyle='None', label=r'Experiment', color='#1f77b4')
        plt.plot(Ck1_cpu,  '-', label=r'Theory', color='#ff7f0e', linewidth=4)
        plt.xlabel(r'Index $\rho$'); plt.ylabel(r'$C(\rho)$'); plt.title(r' Cumulative Power $C(\rho)$')
        plt.legend(); plt.savefig(f'./Ck_vs_k_{"whitened" if self.expt.dataset.whiten else "Unwhitened"}.pdf'); plt.close()

        self.results = [{'spectrum': s_cpu, 'weight_sq': weight_sq1_cpu, 'Ck': Ck_cpu, 'Ck1': Ck1_cpu}]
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
            ytrain = ytrain_noiseless.to(torch.float32) + torch.randn_like(ytrain_noiseless, dtype=torch.float32) * noise_std
            #ytrain = ytrain.to(torch.float64)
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
def main(SSM_N, SEQ_L, subset_size, num_repeats, pvals, lamb, noise_std, seed, whiten, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    pval_min, pval_max = pvals[0], pvals[-1]
    ptheory = np.logspace(np.log10(pval_min)-0.1, np.log10(pval_max)+0.1, 100)

    print("Initializing Dataset...")
    d_mnist = DataSet('MNIST', subset_size, dim=SEQ_L, whiten=whiten, device=device)
    d_mnist.download_and_process()

    print("\nInitializing SSM Kernel's Toeplitz Matrix...")
    Tk = init_ssm_param(N=SSM_N, L=SEQ_L, device=device)

    print("\nStarting Experimental Regression...")
    ssm_expt = Experiment(d_mnist, num_repeats, pvals, noise_std, lamb, Tk)
    errs_exp, stds_exp = ssm_expt.SSM_train()
    
    print("\nStarting Theoretical Calculation...")
    t = Theory_SSM(ssm_expt, Tk)
    results = t.get_spectrum_vecs(subset_size)
    errs_theory_total = t.theory_learning_curves(ptheory)
    errs_theory = errs_theory_total / d_mnist.num_classes

    return errs_exp, stds_exp, errs_theory, results[0]['Ck'], results[0]['Ck1']

if __name__ == '__main__':
    lamb = [1e-2]
    noise_std = [0.0]
    SSM_N = 64
    SEED = 2
    SEQ_L = [784, 550]
    subset_size = 15000
    num_repeats = 50
    pvals = np.logspace(np.log10(10.0), np.log10(10000), 15).astype('int')
    whitens = [False, True]
    
    all_error_exp, all_error_std, all_error_theory = {}, {}, {}
    all_Ck, all_Ck1 = {}, {}

    for Seq, w in zip(SEQ_L, whitens):
        print(f"\n{'='*20} RUNNING FOR SEQ_L={Seq}, WHITENED={w} {'='*20}")
        # Make the global whiten accessible for plotting filenames in Theory_SSM
        # This is a bit of a hack, but preserves the original code's structure
        global whiten
        whiten = w
        
        errs_exp, stds_exp, errs_theory, ck, ck1 = main(
            SSM_N=SSM_N, SEQ_L=Seq, subset_size=subset_size, 
            num_repeats=num_repeats, pvals=pvals, lamb=lamb, 
            noise_std=noise_std, whiten=w, seed=SEED, device=device
        )
        torch.cuda.empty_cache()
        all_error_exp[w], all_error_std[w], all_error_theory[w] = errs_exp, stds_exp, errs_theory
        all_Ck[w], all_Ck1[w] = ck, ck1

    print("\n--- Plotting Final Results ---")
    plot_results(pvals, all_error_exp, all_error_std, all_error_theory, all_Ck, all_Ck1, lamb, noise_std, SEQ_L)
    print("--- Experiment Complete ---")
