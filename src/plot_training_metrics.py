"""Utility script to visualize DCGAN training metrics.

Reads experiments/training_metrics.csv (written by train_dcgan.py) and
saves simple PNG plots for use in your report/presentation.
"""

import os
import csv
from typing import List

import matplotlib.pyplot as plt


def load_metrics(csv_path: str):
    steps: List[int] = []
    epochs: List[int] = []
    lossD: List[float] = []
    lossG: List[float] = []
    D_x: List[float] = []
    D_G_z1: List[float] = []
    D_G_z2: List[float] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            epochs.append(int(row["epoch"]))
            lossD.append(float(row["lossD"]))
            lossG.append(float(row["lossG"]))
            D_x.append(float(row["D_x"]))
            D_G_z1.append(float(row["D_G_z1"]))
            D_G_z2.append(float(row["D_G_z2"]))

    return steps, epochs, lossD, lossG, D_x, D_G_z1, D_G_z2


def main() -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    metrics_path = os.path.join(project_root, "experiments", "training_metrics.csv")

    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Could not find metrics CSV at {metrics_path}")

    steps, epochs, lossD, lossG, D_x, D_G_z1, D_G_z2 = load_metrics(metrics_path)

    plots_dir = os.path.join(project_root, "experiments", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Plot losses vs. step.
    plt.figure(figsize=(8, 4))
    plt.plot(steps, lossD, label="Discriminator loss (lossD)")
    plt.plot(steps, lossG, label="Generator loss (lossG)")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("DCGAN Training Losses")
    plt.legend()
    plt.tight_layout()
    loss_plot_path = os.path.join(plots_dir, "losses.png")
    plt.savefig(loss_plot_path)
    plt.close()

    # Plot discriminator outputs vs. step.
    plt.figure(figsize=(8, 4))
    plt.plot(steps, D_x, label="D(x): real images")
    plt.plot(steps, D_G_z1, label="D(G(z)) while training D")
    plt.plot(steps, D_G_z2, label="D(G(z)) while training G")
    plt.xlabel("Step")
    plt.ylabel("Average sigmoid output")
    plt.title("Discriminator Outputs Over Training")
    plt.legend()
    plt.tight_layout()
    d_plot_path = os.path.join(plots_dir, "discriminator_outputs.png")
    plt.savefig(d_plot_path)
    plt.close()

    print(f"Saved loss plot to {loss_plot_path}")
    print(f"Saved discriminator output plot to {d_plot_path}")


if __name__ == "__main__":
    main()
