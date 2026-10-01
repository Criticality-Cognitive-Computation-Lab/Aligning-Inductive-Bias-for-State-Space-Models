import torch
import torchvision
import torch.nn.functional as F


def robust_pca_whitening(data_matrix, k=None, epsilon=1e-8):
    mean_vector = torch.mean(data_matrix, dim=1, keepdim=True)
    centered_data = data_matrix - mean_vector
    cov_matrix = torch.cov(centered_data)
    eig_vals, eig_vecs = torch.linalg.eigh(cov_matrix)

    if k is not None:
        eig_vals = eig_vals[-k:]
        eig_vecs = eig_vecs[:, -k:]

    d_inv_sqrt = torch.diag(1.0 / torch.sqrt(eig_vals + epsilon))
    whitening_matrix = d_inv_sqrt @ eig_vecs.T
    whitened_data = whitening_matrix @ centered_data
    return whitened_data


def center_and_resize_features(images, dim):
    images = images - torch.mean(images, dim=0, keepdim=True)
    if dim > images.shape[1]:
        raise ValueError(f"Requested dim={dim}, but CIFAR10 has only {images.shape[1]} raw features.")
    return images[:, :dim]


def load_and_process_cifar10(dim, device, root="./data", whiten=True):
    train_dataset = torchvision.datasets.CIFAR10(root=root, train=True, download=True)

    images = torch.from_numpy(train_dataset.data).to(dtype=torch.float32) / 255.0
    images = images.permute(0, 3, 1, 2).reshape(-1, 32 * 32 * 3)
    images = images.to(device)

    if dim != 32 * 32 * 3 and whiten:
        images = robust_pca_whitening(images.T, dim).T
    else:
        images = center_and_resize_features(images, dim)

    labels = torch.tensor(train_dataset.targets, device=device)
    labels = F.one_hot(labels, 10).to(torch.float32)

    return {"input": images, "label": labels}
