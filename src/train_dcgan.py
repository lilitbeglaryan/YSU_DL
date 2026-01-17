"""Training script for DCGAN on CelebA.

This script wires together the dataset, generator, discriminator, and
training loop. It is intentionally minimal and heavily commented so you
can understand each step.
"""

import os
import csv
from typing import Tuple, cast

import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torchvision.utils import save_image, make_grid

from .dataset import get_celeba_dataloader
from .models import Generator, Discriminator


def weights_init(m: nn.Module) -> None:
    """Initialize model weights as recommended in the DCGAN paper.

    Convolutional and batch norm layers are initialized with small
    random values; this helps training start in a stable region.
    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        weight = cast(Tensor, m.weight)
        nn.init.normal_(weight, 0.0, 0.02)
    elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
        weight = cast(Tensor, m.weight)
        bias = cast(Tensor, m.bias)
        nn.init.normal_(weight, 1.0, 0.02)
        nn.init.constant_(bias, 0)


def train(
    data_root: str,
    output_dir: str = "experiments",
    latent_dim: int = 100,
    batch_size: int = 64,
    num_epochs: int = 20,
    lr: float = 2e-4,
    beta1: float = 0.5,
    subset_size: int = 50000,
    eval_partition_path: str | None = None,
) -> None:
    """Main training loop for DCGAN.

    Args:
        data_root: Path to CelebA aligned & cropped images folder.
        output_dir: Folder to store generated samples and model checkpoints.
        latent_dim: Size of latent noise vector z.
        batch_size: Images per batch (reduce if CPU is slow).
        num_epochs: Number of training epochs.
        lr: Learning rate for Adam optimizer.
        beta1: Beta1 parameter for Adam (DCGAN commonly uses 0.5).
        subset_size: Number of images to sample from the dataset for faster CPU training.
        eval_partition_path: Optional path to list_eval_partition.txt for
            using the official train/val/test split. If None, all images in
            data_root are treated as training data.
    """
    # Automatically select device: use GPU (CUDA) if available, otherwise CPU.
    # This lets you benefit from accelerators on other machines while still
    # running correctly on CPU-only setups.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure output directories exist.
    samples_dir = os.path.join(output_dir, "samples")
    checkpoints_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    # Create the training data loader. If eval_partition_path is provided,
    # only images marked as "train" (status 0) in list_eval_partition.txt
    # will be used; otherwise, all images in data_root are treated as train.
    train_loader = get_celeba_dataloader(
        root_dir=data_root,
        batch_size=batch_size,
        num_workers=0,  # 0 is safest on Windows/CPU
        subset_size=subset_size,
        split="train",
        eval_partition_path=eval_partition_path,
    )

    # Instantiate models and move them to the selected device.
    netG = Generator(latent_dim=latent_dim).to(device)
    netD = Discriminator().to(device)

    # Apply DCGAN weight initialization.
    netG.apply(weights_init)
    netD.apply(weights_init)

    # Define loss function: BCEWithLogitsLoss combines sigmoid + BCE.
    criterion = nn.BCEWithLogitsLoss()

    # Optimizers for generator and discriminator.
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    # Fixed noise vector for monitoring generator's progress over epochs
    # (for each epoch we have 64 batch size,so we have 64 հատ 100dimensional noise vector).
    fixed_noise = torch.randn(64, latent_dim, device=device)

    step = 0  # Global step counter for logging.
    metrics_history = []  # Collect training metrics for later visualization.

    for epoch in range(num_epochs):
        for real_images in train_loader:
            # Move real batch to device (CPU in this case).
            real_images = real_images.to(device)
            b_size = real_images.size(0)

            # Create real and fake labels.
            # We use 1.0 for real and 0.0 for fake; label smoothing could
            # be added here if needed.
            real_labels = torch.ones(b_size, device=device)
            fake_labels = torch.zeros(b_size, device=device)

            # ---------------------
            # 1. Update Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
            # ---------------------
            netD.zero_grad()

            # Forward real batch through D.
            real_logits = netD(real_images)
            lossD_real = criterion(real_logits, real_labels)

            # Generate a batch of fake images.
            noise = torch.randn(b_size, latent_dim, device=device)
            fake_images = netG(noise).detach()  # detach: do not backprop to G when training D

            # Forward fake batch through D.
            fake_logits = netD(fake_images)
            lossD_fake = criterion(fake_logits, fake_labels)

            # Total discriminator loss is sum of real and fake losses.
            lossD = lossD_real + lossD_fake
            lossD.backward()
            optimizerD.step()

            # ---------------------
            # 2. Update Generator: maximize log(D(G(z)))
            # (equivalently minimize BCE with target 1 for fake images)
            # ---------------------
            netG.zero_grad()

            # Generate fresh fake images for generator update.
            noise = torch.randn(b_size, latent_dim, device=device)
            fake_images = netG(noise)

            # We want discriminator to think these are real (target label = 1).
            fake_logits_for_G = netD(fake_images)
            lossG = criterion(fake_logits_for_G, real_labels)  # real_labels = 1
            lossG.backward()
            optimizerG.step()

            # Track a few useful metrics for later plotting.
            with torch.no_grad():
                # Average discriminator outputs (after sigmoid) on real and fake.
                D_x = torch.sigmoid(real_logits).mean().item()
                D_G_z1 = torch.sigmoid(fake_logits).mean().item()
                D_G_z2 = torch.sigmoid(fake_logits_for_G).mean().item()

            metrics_history.append(
                {
                    "step": step,
                    "epoch": epoch + 1,
                    "lossD": lossD.item(),
                    "lossG": lossG.item(),
                    "D_x": D_x,
                    "D_G_z1": D_G_z1,
                    "D_G_z2": D_G_z2,
                }
            )

            if step % 200 == 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}] Step {step}: "
                    f"LossD={lossD.item():.4f}, LossG={lossG.item():.4f}"
                )

            step += 1

        # At the end of each epoch, save a grid of generated images using fixed noise.
        with torch.no_grad():
            fake = netG(fixed_noise).detach().cpu()
        # Make a grid of images (8x8) and de-normalize from [-1, 1] back to [0, 1].
        grid = make_grid(fake, nrow=8, normalize=True, value_range=(-1, 1))
        save_path = os.path.join(samples_dir, f"epoch_{epoch+1:03d}.png")
        save_image(grid, save_path)
        print(f"Saved sample grid to {save_path}")

        # Save checkpoints so you can resume or inspect later.
        torch.save(netG.state_dict(), os.path.join(checkpoints_dir, f"netG_epoch_{epoch+1:03d}.pth"))
        torch.save(netD.state_dict(), os.path.join(checkpoints_dir, f"netD_epoch_{epoch+1:03d}.pth"))

    # After training finishes, save collected metrics to a CSV file
    # so you can visualize loss curves and discriminator behavior.
    metrics_path = os.path.join(output_dir, "training_metrics.csv")
    fieldnames = ["step", "epoch", "lossD", "lossG", "D_x", "D_G_z1", "D_G_z2"]
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics_history)
    print(f"Saved training metrics to {metrics_path}")


def generate_samples(
    checkpoint_path: str,
    output_path: str = os.path.join("experiments", "inference_samples.png"),
    latent_dim: int = 100,
    num_images: int = 64,
) -> None:
    """Generate a grid of face images from a trained generator checkpoint.

    This is a small utility for inference: it loads a saved Generator,
    samples random latent vectors, and saves an image grid to disk.

    Args:
        checkpoint_path: Path to the saved generator weights (.pth file).
        output_path: Where to save the generated image grid.
        latent_dim: Size of the latent noise vector z (must match training).
        num_images: How many images to generate for the grid.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Recreate the generator and load its saved weights.
    netG = Generator(latent_dim=latent_dim).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    netG.load_state_dict(state_dict)
    netG.eval()

    # Sample random noise and generate images.
    with torch.no_grad():
        noise = torch.randn(num_images, latent_dim, device=device)
        fake = netG(noise).detach().cpu()

    # Pick a roughly square grid layout.
    nrow = max(1, int(num_images ** 0.5))
    grid = make_grid(fake, nrow=nrow, normalize=True, value_range=(-1, 1))

    # Ensure output directory exists and save the grid.
    out_dir = os.path.dirname(output_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    save_image(grid, output_path)
    print(f"Saved generated samples to {output_path}")


if __name__ == "__main__":
    # When you run this file directly, it will start training DCGAN using
    # images from data/celeba/img_align_celeba. Make sure you downloaded
    # and extracted CelebA aligned & cropped images there.
    celeba_root = os.path.join("data", "celeba", "img_align_celeba")
    if not os.path.isdir(celeba_root):
        print(
            "CelebA images not found. Please extract aligned & cropped "
            f"images into: {celeba_root}"
        )
    else:
        train(
            data_root=celeba_root,
            output_dir="experiments",
            latent_dim=100,
            batch_size=64,
            num_epochs=10,  # Reasonable for CPU with ~15k images
            lr=2e-4,
            beta1=0.5,
            subset_size=15000,  # Use 15k-image subset for better quality
            eval_partition_path=os.path.join("data", "list_eval_partition.txt"),
        )
