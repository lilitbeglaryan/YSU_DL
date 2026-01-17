# YSU Deep Learning Final Project: DCGAN on CelebA

## Dataset

This project uses the **CelebA aligned and cropped** face dataset. Because CelebA is a large, third‑party dataset, the raw images are **not** included in this repository to keep the repository size manageable and to respect distribution practices.

To reproduce the experiments:

1. Download CelebA (aligned & cropped) from the official source (for example, the Large-scale CelebFaces Attributes (CelebA) dataset page hosted by the authors).
2. Extract the aligned & cropped images into the following folder relative to the project root:
   - `data/celeba/img_align_celeba/`
3. Place the official `list_eval_partition.txt` file into:
   - `data/list_eval_partition.txt`

The training scripts will look for images under `data/celeba/img_align_celeba` and use `list_eval_partition.txt` to select the official train/validation/test splits.

Only **generated samples** and **plots** (for example, files under `experiments/samples*` and `experiments/plots`) are tracked in Git so that readers can see example outputs without downloading the full CelebA dataset.
