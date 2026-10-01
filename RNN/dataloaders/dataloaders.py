import torchvision
import torchvision.transforms as transforms
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

#TODO: Add SC and other frequency-dependent tasks' data loaders
#NOTE: sequence=True means the data is reshaped for RNN input, the typical shape is (batch_size, sequence_length, input_size=1)

def get_mnist_loaders(batch_size=128, sequence=True, **kwargs):
    '''
    Returns DataLoader objects for MNIST dataset.
    Args:
        batch_size (int): Batch size for DataLoader.
        sequence (bool): If True, reshape images to (784, 1) for RNN input.
    Returns:
        train_loader, test_loader: DataLoader objects for MNIST dataset.
    '''
    train_subset_ratio = kwargs.get('train_subset_ratio', 1.0)
    num_workers = kwargs.get('num_workers', 4)
    transform = transforms.Compose([
        transforms.ToTensor(),                          # (1, 28, 28)
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1, 1)) if sequence else transforms.Lambda(lambda x: x)     # (784, 1)
    ])

    train_set = datasets.MNIST(
        root="./data", train=True, download=True,
        transform=transform
    )
    test_set = datasets.MNIST(
        root="./data", train=False, download=True,
        transform=transform
    )
    if train_subset_ratio < 1.0:
        subset_size = int(len(train_set) * train_subset_ratio)
        train_set, _ = torch.utils.data.random_split(train_set, [subset_size, len(train_set) - subset_size])
        
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)

    return train_loader, test_loader


def get_cifar_loaders(batch_size=128, sequence=True, **kwargs):
    '''
    Returns DataLoader objects for CIFAR10 dataset.
    Args:
        batch_size (int): Batch size for DataLoader.
        gray_scale (bool): If True, convert images to grayscale.
        sequence (bool): If True, reshape images to (1024, C) for RNN input.
    Returns:
        train_loader, test_loader: DataLoader objects for CIFAR10 dataset.
    '''
    gray_scale = kwargs.get('gray_scale', True)
    train_subset_ratio = kwargs.get('train_subset_ratio', 1.0)
    num_workers = kwargs.get('num_workers', 4)
    if gray_scale:
        # Grayscale CIFAR10 normalization using pre-calculated stats
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize((0.4733,), (0.2516,)),
            transforms.Lambda(lambda x: x.view(-1, 1)) if sequence else transforms.Lambda(lambda x: x)  # (1024, 1)
        ])
    else:
        # Color CIFAR10 normalization (using standard stats for 3 channels)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                 std=[0.2023, 0.1994, 0.2010]),
            transforms.Lambda(lambda x: x.view(-1, 3)) if sequence else transforms.Lambda(lambda x: x) # (1024, 3)
        ])
    train_set = torchvision.datasets.CIFAR10(root='./data', train=True,
                                             transform=transform, download=True)
    test_set  = torchvision.datasets.CIFAR10(root='./data', train=False,
                                             transform=transform, download=True)
    if train_subset_ratio < 1.0:
        subset_size = int(len(train_set) * train_subset_ratio)
        train_set, _ = torch.utils.data.random_split(train_set, [subset_size, len(train_set) - subset_size])
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader
