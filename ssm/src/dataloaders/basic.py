"""Implementation of basic benchmark datasets used in S4 experiments: MNIST, CIFAR10 and Speech Commands."""

import numpy as np
import torch
import torchvision
from einops.layers.torch import Rearrange
from src.utils import permutations

from src.dataloaders.base import default_data_path, ImageResolutionSequenceDataset, ResolutionSequenceDataset, SequenceDataset


class MNIST(SequenceDataset):
    _name_ = "mnist"
    d_input = 1
    d_output = 10
    l_output = 0
    L = 784

    @property
    def init_defaults(self):
        return {
            "permute": True,
            "val_split": 0.1,
            "train_subset_ratio": 1.0,
            "seed": 42,  # For train/val split
        }

    def setup(self):
        self.data_dir = self.data_dir or default_data_path / self._name_

        transform_list = [
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda x: x.view(self.d_input, self.L).t()),
        ]  # (L, d_input)
        if self.permute:
            # below is another permutation that other works have used
            # permute = np.random.RandomState(92916)
            # permutation = torch.LongTensor(permute.permutation(784))
            permutation = permutations.bitreversal_permutation(self.L)
            transform_list.append(
                torchvision.transforms.Lambda(lambda x: x[permutation])
            )
        # TODO does MNIST need normalization?
        # torchvision.transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
        transform = torchvision.transforms.Compose(transform_list)
        self.dataset_train = torchvision.datasets.MNIST(
            self.data_dir,
            train=True,
            download=True,
            transform=transform,
        )
        self.dataset_test = torchvision.datasets.MNIST(
            self.data_dir,
            train=False,
            transform=transform,
        )
        self.split_train_val(self.val_split)
        from src.dataloaders.lra import subsample_dataset
        if hasattr(self, "train_subset_ratio") and self.train_subset_ratio < 1.0:
            self.dataset_train = subsample_dataset(self.dataset_train, self.train_subset_ratio)

    def __str__(self):
        return f"{'p' if self.permute else 's'}{self._name_}"


class CIFAR10(ImageResolutionSequenceDataset):
    _name_ = "cifar"
    d_output = 10
    l_output = 0

    @property
    def init_defaults(self):
        return {
            "permute": None,
            "grayscale": False,
            "tokenize": False,  # if grayscale, tokenize into discrete byte inputs
            "augment": False,
            "cutout": False,
            "rescale": None,
            "random_erasing": False,
            "val_split": 0.1,
            "seed": 42,  # For validation split
        }

    @property
    def d_input(self):
        if self.grayscale:
            if self.tokenize:
                return 256
            else:
                return 1
        else:
            assert not self.tokenize
            return 3

    def setup(self):
        img_size = 32
        if self.rescale:
            img_size //= self.rescale

        if self.grayscale:
            preprocessors = [
                torchvision.transforms.Grayscale(),
                torchvision.transforms.ToTensor(),
            ]
            permutations_list = [
                torchvision.transforms.Lambda(
                    lambda x: x.view(1, img_size * img_size).t()
                )  # (L, d_input)
            ]

            if self.tokenize:
                preprocessors.append(
                    torchvision.transforms.Lambda(lambda x: (x * 255).long())
                )
                permutations_list.append(Rearrange("l 1 -> l"))
            else:
                preprocessors.append(
                    torchvision.transforms.Normalize(
                        mean=122.6 / 255.0, std=61.0 / 255.0
                    )
                )
        else:
            preprocessors = [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)
                ),
            ]
            permutations_list = [
                torchvision.transforms.Lambda(
                    Rearrange("z h w -> (h w) z", z=3, h=img_size, w=img_size)
                )  # (L, d_input)
            ]

        # Permutations and reshaping
        if self.permute == "br":
            permutation = permutations.bitreversal_permutation(img_size * img_size)
            print("bit reversal", permutation)
            permutations_list.append(torchvision.transforms.Lambda(lambda x: x[permutation]))
        elif self.permute == "snake":
            permutation = permutations.snake_permutation(img_size, img_size)
            print("snake", permutation)
            permutations_list.append(torchvision.transforms.Lambda(lambda x: x[permutation]))
        elif self.permute == "hilbert":
            permutation = permutations.hilbert_permutation(img_size)
            print("hilbert", permutation)
            permutations_list.append(torchvision.transforms.Lambda(lambda x: x[permutation]))
        elif self.permute == "transpose":
            permutation = permutations.transpose_permutation(img_size, img_size)
            transform = torchvision.transforms.Lambda(
                lambda x: torch.cat([x, x[permutation]], dim=-1)
            )
            permutations_list.append(transform)
        elif self.permute == "2d":  # h, w, c
            permutation = torchvision.transforms.Lambda(
                    Rearrange("(h w) c -> h w c", h=img_size, w=img_size)
                )
            permutations_list.append(permutation)
        elif self.permute == "2d_transpose":  # c, h, w
            permutation = torchvision.transforms.Lambda(
                    Rearrange("(h w) c -> c h w", h=img_size, w=img_size)
                )
            permutations_list.append(permutation)

        # Augmentation
        if self.augment:
            augmentations = [
                torchvision.transforms.RandomCrop(
                    img_size, padding=4, padding_mode="symmetric"
                ),
                torchvision.transforms.RandomHorizontalFlip(),
            ]

            post_augmentations = []
            if self.cutout:
                post_augmentations.append(Cutout(1, img_size // 2))
                pass
            if self.random_erasing:
                # augmentations.append(RandomErasing())
                pass
        else:
            augmentations, post_augmentations = [], []
        transforms_train = (
            augmentations + preprocessors + post_augmentations + permutations_list
        )
        transforms_eval = preprocessors + permutations_list

        transform_train = torchvision.transforms.Compose(transforms_train)
        transform_eval = torchvision.transforms.Compose(transforms_eval)
        self.dataset_train = torchvision.datasets.CIFAR10(
            f"{default_data_path}/{self._name_}",
            train=True,
            download=True,
            transform=transform_train,
        )
        self.dataset_test = torchvision.datasets.CIFAR10(
            f"{default_data_path}/{self._name_}", train=False, transform=transform_eval
        )

        if self.rescale:
            print(f"Resizing all images to {img_size} x {img_size}.")
            self.dataset_train.data = self.dataset_train.data.reshape((self.dataset_train.data.shape[0], 32 // self.rescale, self.rescale, 32 // self.rescale, self.rescale, 3)).max(4).max(2).astype(np.uint8)
            self.dataset_test.data = self.dataset_test.data.reshape((self.dataset_test.data.shape[0], 32 // self.rescale, self.rescale, 32 // self.rescale, self.rescale, 3)).max(4).max(2).astype(np.uint8)

        self.split_train_val(self.val_split)
        from src.dataloaders.lra import subsample_dataset
        if hasattr(self, "train_subset_ratio") and self.train_subset_ratio < 1.0:
            self.dataset_train = subsample_dataset(self.dataset_train, self.train_subset_ratio)

    def __str__(self):
        return f"{'p' if self.permute else 's'}{self._name_}"

class SpeechCommands(ResolutionSequenceDataset):
    _name_ = "sc"

    @property
    def init_defaults(self):
        return {
            "mfcc": False,
            "dropped_rate": 0.0,
            "length": 16000,
            "all_classes": False,
        }

    @property
    def d_input(self):
        _d_input = 20 if self.mfcc else 1
        _d_input += 1 if self.dropped_rate > 0.0 else 0
        return _d_input

    @property
    def d_output(self):
        return 10 if not self.all_classes else 35

    @property
    def l_output(self):
        return 0

    @property
    def L(self):
        return 161 if self.mfcc else self.length


    def setup(self):
        self.data_dir = self.data_dir or default_data_path # TODO make same logic as other classes

        from src.dataloaders.datasets.sc import _SpeechCommands

        # TODO refactor with data_dir argument
        self.dataset_train = _SpeechCommands(
            partition="train",
            length=self.L,
            mfcc=self.mfcc,
            sr=1,
            dropped_rate=self.dropped_rate,
            path=self.data_dir,
            all_classes=self.all_classes,
            train_subset_ratio=getattr(self, 'train_subset_ratio', 1.0),
            seed=getattr(self, 'seed', None),
        )

        self.dataset_val = _SpeechCommands(
            partition="val",
            length=self.L,
            mfcc=self.mfcc,
            sr=1,
            dropped_rate=self.dropped_rate,
            path=self.data_dir,
            all_classes=self.all_classes,
            train_subset_ratio=getattr(self, 'train_subset_ratio', 1.0),
            seed=getattr(self, 'seed', None),
        )

        self.dataset_test = _SpeechCommands(
            partition="test",
            length=self.L,
            mfcc=self.mfcc,
            sr=1,
            dropped_rate=self.dropped_rate,
            path=self.data_dir,
            all_classes=self.all_classes,
            train_subset_ratio=getattr(self, 'train_subset_ratio', 1.0),
            seed=getattr(self, 'seed', None),
        )


class PrimateReaching(SequenceDataset):
    _name_ = "primate_reaching"

    @property
    def init_defaults(self):
        return {
            "filename": "indy_20170131_02",  # Default file to use
            "num_steps": 1,
            "train_ratio": 0.8,
            "val_ratio": 0.1,  # test_ratio = 1 - train_ratio - val_ratio
            "label_series": False,
            "biological_delay": 0,
            "spike_sorting": False,
            "stride": 0.004,
            "bin_width": 0.028,
            "max_segment_length": 2000,
            "split_num": 1,
            "remove_segments_inactive": False,
            "download": True,
            "seed": 42,
        }

    @property
    def d_input(self):
        # indy has 96 channels, loco has 192 channels
        if "indy" in self.filename:
            return 96
        elif "loco" in self.filename:
            return 192
        else:
            raise ValueError("Unexpected filename. Filename should be of either indy or loco")

    @property
    def d_output(self):
        return 2  # x, y coordinates for reaching task

    @property
    def l_output(self):
        return 0  # Classification, not generation

    @property
    def L(self):
        # This will be set after data loading, for now use a default
        return getattr(self, '_sequence_length', 1000)

    def setup(self):
        self.data_dir = self.data_dir or default_data_path / self._name_
        
        # Import the neurobench dataset
        import sys
        import os
        neurobench_path = os.path.join(os.path.dirname(__file__), '..', '..', 'neurobench')
        if neurobench_path not in sys.path:
            sys.path.append(neurobench_path)
        
        from neurobench.datasets.primate_reaching import PrimateReaching as NeuroBenchPrimateReaching

        # Create the neurobench dataset instance
        self.neurobench_dataset = NeuroBenchPrimateReaching(
            file_path=str(self.data_dir),
            filename=self.filename,
            num_steps=self.num_steps,
            train_ratio=self.train_ratio,
            label_series=self.label_series,
            biological_delay=self.biological_delay,
            spike_sorting=self.spike_sorting,
            stride=self.stride,
            bin_width=self.bin_width,
            max_segment_length=self.max_segment_length,
            split_num=self.split_num,
            remove_segments_inactive=self.remove_segments_inactive,
            download=self.download,
        )
        
        # Set sequence length based on loaded data
        self._sequence_length = self.neurobench_dataset.samples.shape[1]

        # Create train/val/test splits
        self.dataset_train = PrimateReachingWrapper(
            self.neurobench_dataset, 
            partition='train',
            train_subset_ratio=getattr(self, 'train_subset_ratio', 1.0),
            seed=getattr(self, 'seed', 42)
        )
        
        # Calculate val/test split from remaining data
        remaining_ratio = 1.0 - self.train_ratio
        val_ratio_adjusted = self.val_ratio / remaining_ratio if remaining_ratio > 0 else 0.5
        
        self.dataset_val = PrimateReachingWrapper(
            self.neurobench_dataset, 
            partition='val',
            val_ratio=val_ratio_adjusted
        )
        
        self.dataset_test = PrimateReachingWrapper(
            self.neurobench_dataset, 
            partition='test', 
            val_ratio=val_ratio_adjusted
        )

    def __str__(self):
        return f"{self._name_}_{self.filename}"


class PrimateReachingWrapper(torch.utils.data.Dataset):
    """Wrapper to adapt NeuroBench PrimateReaching to S4 format"""
    
    def __init__(self, neurobench_dataset, partition='train', train_subset_ratio=1.0, seed=42, val_ratio=0.5):
        self.neurobench_dataset = neurobench_dataset
        self.partition = partition
        
        # Get the appropriate indices for this partition
        if partition == 'train':
            self.indices = neurobench_dataset.ind_train
            # Apply subset ratio if specified
            if train_subset_ratio < 1.0:
                import numpy as np
                np.random.seed(seed)
                n_samples = int(len(self.indices) * train_subset_ratio)
                self.indices = np.random.choice(self.indices, n_samples, replace=False)
        elif partition == 'val':
            # Split val/test from the original val+test indices
            all_val_test = neurobench_dataset.ind_val + neurobench_dataset.ind_test
            split_point = int(len(all_val_test) * val_ratio)
            self.indices = all_val_test[:split_point]
        elif partition == 'test':
            all_val_test = neurobench_dataset.ind_val + neurobench_dataset.ind_test
            split_point = int(len(all_val_test) * val_ratio)
            self.indices = all_val_test[split_point:]
        else:
            raise ValueError(f"Unknown partition: {partition}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # Get the actual index in the neurobench dataset
        actual_idx = self.indices[idx]
        
        # Get data from neurobench dataset
        # NeuroBench dataset returns (sample, label) where:
        # sample: (num_steps, num_features) - already transposed by neurobench
        # label: (2,) - x, y velocity at the target timestep
        sample, label = self.neurobench_dataset[actual_idx]
        
        # Convert to tensors and ensure proper format for S4
        if isinstance(sample, np.ndarray):
            sample = torch.tensor(sample, dtype=torch.float32)
        if isinstance(label, np.ndarray):
            label = torch.tensor(label, dtype=torch.float32)
            
        # sample is already in (sequence_length, num_features) format from neurobench
        
        return sample, label
