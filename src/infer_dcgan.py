"""Simple CLI to run DCGAN inference using a saved generator checkpoint.

Usage example (from project root):

    python -m src.infer_dcgan \
        --checkpoint experiments/checkpoints/netG_epoch_005.pth \
        --output experiments/inference_samples_epoch5.png \
        --latent-dim 100 --num-images 64
"""

import argparse
import os

from .train_dcgan import generate_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate face samples from a trained DCGAN generator.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the saved generator checkpoint (.pth)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("experiments", "inference_samples.png"),
        help="Path to save the generated image grid (PNG)",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=100,
        help="Latent vector dimensionality (must match training)",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=64,
        help="Number of images to generate for the grid",
    )

    args = parser.parse_args()

    generate_samples(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        latent_dim=args.latent_dim,
        num_images=args.num_images,
    )


if __name__ == "__main__":
    main()
