"""DCGAN generator and discriminator definitions for CelebA 64x64.
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """Generator network that maps a latent vector z to a 64x64x3 face image.

    Architecture is a standard DCGAN-style stack of transposed convolutions
    that progressively upsample the spatial resolution.
    """

    def __init__(self, latent_dim: int = 100, feature_maps: int = 64, out_channels: int = 3):
        """Initialize the generator.

        Args:
            latent_dim: Size of the input noise vector z.
            feature_maps: Base number of feature maps (controls model capacity).
            out_channels: Number of channels in the output image (3 for RGB).
        """
        super().__init__()

        # The network uses ConvTranspose2d layers to go from 1x1 to 64x64.
        # Shape is assumed to be latent_dim=100 and feature_maps=64.
        self.net = nn.Sequential(
            # Input: (latent_dim) x 1 x 1 -> (feature_maps*8) x 4 x 4
            nn.ConvTranspose2d(latent_dim, feature_maps * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.ReLU(inplace=True),

            # (feature_maps*8) x 4 x 4 -> (feature_maps*4) x 8 x 8
            nn.ConvTranspose2d(feature_maps * 8, feature_maps * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.ReLU(inplace=True),

            # (feature_maps*4) x 8 x 8 -> (feature_maps*2) x 16 x 16
            nn.ConvTranspose2d(feature_maps * 4, feature_maps * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(inplace=True),

            # (feature_maps*2) x 16 x 16 -> (feature_maps) x 32 x 32
            nn.ConvTranspose2d(feature_maps * 2, feature_maps, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps),
            nn.ReLU(inplace=True),

            # (feature_maps) x 32 x 32 -> (out_channels) x 64 x 64
            nn.ConvTranspose2d(feature_maps, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),  # Output values in [-1, 1] for normalized images
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Generate images from latent vectors.

        Args:
            z: Tensor of shape (batch_size, latent_dim) representing noise.

        Returns:
            Generated images of shape (batch_size, 3, 64, 64) with values in [-1, 1].
        """
        # Reshape z to (batch_size, latent_dim=100, 1, 1) to feed ConvTranspose2d.
        z = z.view(z.size(0), z.size(1), 1, 1)
        return self.net(z)


class Discriminator(nn.Module):
    """Discriminator network that outputs a real/fake score for 64x64x3 images.

    Standard DCGAN-style stack of convolutions that downsample the image
    and end with a single logit output.
    """

    def __init__(self, feature_maps: int = 64, in_channels: int = 3):
        """Initialize the discriminator.

        Args:
            feature_maps: Base number of feature maps (controls model capacity).
            in_channels: Number of channels in the input image (3 for RGB).
        """
        super().__init__()

        self.net = nn.Sequential(
            # Input: (in_channels) x 64 x 64 -> (feature_maps) x 32 x 32
            nn.Conv2d(in_channels, feature_maps, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # (feature_maps) x 32 x 32 -> (feature_maps*2) x 16 x 16
            nn.Conv2d(feature_maps, feature_maps * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # (feature_maps*2) x 16 x 16 -> (feature_maps*4) x 8 x 8
            nn.Conv2d(feature_maps * 2, feature_maps * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # (feature_maps*4) x 8 x 8 -> (feature_maps*8) x 4 x 4
            nn.Conv2d(feature_maps * 4, feature_maps * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # (feature_maps*8) x 4 x 4 -> 1 x 1 x 1 (single logit)
            nn.Conv2d(feature_maps * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute real/fake logits for input images.

        Args:
            x: Input images of shape (batch_size, 3, 64, 64) normalized to [-1, 1].

        Returns:
            Logits of shape (batch_size,) (one scalar per image).
        """
        out = self.net(x)
        # out has shape (batch_size, 1, 1, 1); we flatten to (batch_size,).
        return out.view(out.size(0))
