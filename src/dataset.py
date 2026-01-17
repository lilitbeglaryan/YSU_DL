"""Dataset and DataLoader utilities for CelebA (aligned & cropped) on CPU.

This file assumes you download the aligned & cropped CelebA images into
`data/celeba/img_align_celeba/` and, optionally, use the official
train/val/test partition file to create splits.
"""

import os
from typing import Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as T


class CelebADataset(Dataset):
    """Simple dataset for loading aligned & cropped CelebA images.

    For this project we treat CelebA as an *unconditional* dataset: we only
    use the face images and ignore attribute/identity labels.
    """

    def __init__(
        self,
        root_dir: str,
        transform: Optional[T.Compose] = None,
        eval_partition_path: Optional[str] = None,
        allowed_statuses: Optional[Tuple[int, ...]] = None,
    ) -> None:
        """Initialize the dataset.

        Args:
            root_dir: Path to the folder containing CelebA images
                      (e.g., data/celeba/img_align_celeba).
            transform: torchvision transforms to apply to each image.
            eval_partition_path: Optional path to list_eval_partition.txt.
            allowed_statuses: Optional tuple of statuses to keep
                              (0=train, 1=val, 2=test).
        """
        self.root_dir = root_dir
        self.transform = transform

        # Optionally restrict filenames based on the official
        # list_eval_partition.txt split file.
        allowed_names = None
        if eval_partition_path is not None and allowed_statuses is not None and os.path.isfile(eval_partition_path):
            allowed = set()
            with open(eval_partition_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 2:
                        continue
                    fname, status_str = parts
                    try:
                        status = int(status_str)
                    except ValueError:
                        continue
                    if status in allowed_statuses:
                        allowed.add(fname)
            allowed_names = allowed

        # Collect all image file names in the directory, optionally
        # filtered by the allowed partition names.
        self.image_files = [
            f
            for f in sorted(os.listdir(root_dir))
            if (f.lower().endswith(".jpg") or f.lower().endswith(".png"))
            and (allowed_names is None or f in allowed_names)
        ]

        if len(self.image_files) == 0:
            raise RuntimeError(f"No images found in {root_dir}. Did you download CelebA and set the split correctly?")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Load and return one image as a tensor.

        Args:
            idx: Index of the image in the dataset.

        Returns:
            A tensor image of shape (3, 64, 64), normalized to [-1, 1].
        """
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)

        # Open image with PIL and force RGB mode.
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img # type: ignore


def get_celeba_dataloader(
    root_dir: str,
    batch_size: int = 64,
    num_workers: int = 0,
    subset_size: Optional[int] = None,
    split: str = "train",
    eval_partition_path: Optional[str] = None,
) -> DataLoader:
    """Create a DataLoader for CelebA aligned & cropped images.

    Args:
        root_dir: Path to the CelebA image folder.
        batch_size: Number of images per batch.
        num_workers: Data loading workers; on Windows/CPU, 0 or 1 is safest.
        subset_size: If provided, randomly use only this many images
                     (useful for faster CPU-only experiments).
        split: Which official split to use: "train", "val", or "test".
        eval_partition_path: Optional path to list_eval_partition.txt.

    Returns:
        A PyTorch DataLoader that yields normalized image batches.
    """
    # Map split name to allowed evaluation statuses.
    split = split.lower()
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of 'train', 'val', or 'test'")

    status_map = {"train": (0,), "val": (1,), "test": (2,)}
    allowed_statuses = status_map[split]

    # Compose basic transforms: resize to 64x64, convert to tensor, normalize.
    transform = T.Compose([
        T.Resize((64, 64)),
        T.ToTensor(),  # Converts to [0, 1]
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # -> [-1, 1]
    ])

    dataset = CelebADataset(
        root_dir=root_dir,
        transform=transform,
        eval_partition_path=eval_partition_path,
        allowed_statuses=allowed_statuses,
    )

    # Optionally restrict to a subset for faster CPU training.
    if subset_size is not None and subset_size < len(dataset):
        indices = torch.randperm(len(dataset))[:subset_size]
        dataset = Subset(dataset, indices) # type: ignore

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle images every epoch
        num_workers=num_workers,
        pin_memory=False,  # CPU-only training, no need to pin
    )

    return loader

