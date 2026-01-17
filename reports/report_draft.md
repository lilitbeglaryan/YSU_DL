## Introduction

Generative models that can synthesize realistic human faces have become an important tool in computer vision, with applications in data augmentation, content creation, and privacy‑preserving analysis. In this project, I study a Deep Convolutional Generative Adversarial Network (DCGAN) trained on the CelebA aligned and cropped face dataset. The goal is to learn a mapping from a low‑dimensional latent vector to 64×64 RGB face images so that the generator can produce plausible new faces that resemble the training distribution without memorizing individual examples.

The focus of the work is not on achieving state‑of‑the‑art image quality, but on implementing and understanding a complete GAN pipeline under realistic resource constraints (CPU‑only training and a limited subset of the data). I therefore implement DCGAN in PyTorch, train it on a subset of CelebA, monitor losses and discriminator outputs over time, and qualitatively evaluate the evolution of generated samples across epochs.

## Related Work

Generative Adversarial Networks (GANs) were introduced by Goodfellow et al. as a framework where a generator and a discriminator are trained in an adversarial game: the generator learns to produce synthetic samples, while the discriminator learns to distinguish real data from generated data. Radford et al. later proposed DCGAN, which showed that using fully convolutional generator and discriminator architectures with batch normalization and carefully chosen activation functions can significantly improve stability and image quality on natural image datasets such as LSUN and CelebA.

Since DCGAN, many extensions have been proposed to address instability and mode collapse (a failure mode where the generator does not explore the full data distribution and instead produces only a few very similar images that the discriminator still classifies as real). Wasserstein GAN (WGAN) and WGAN‑GP modify the loss function and regularization to provide more stable gradients and a meaningful measure of sample quality. More recently, architectures such as Progressive GAN and StyleGAN families have advanced the state of the art in high‑resolution face synthesis, introducing ideas like progressive growing, style‑based generators, and improved normalization schemes. In this project I deliberately use the original DCGAN formulation as a simple and well‑understood baseline that is feasible to train on CPU and still captures the core ideas behind modern GAN‑based face generators.

I will try to expand the project to use a second modification of these GANs (probably WGAN‑GP) on Google Colab and compare it with the DCGAN results.

## Methodology and Model Architecture

I use the CelebA aligned and cropped dataset, which contains color face images roughly centered and aligned on the eyes and mouth. For this project I resize all images to 64×64 pixels and normalize RGB channels to the range [−1, 1]. Only the official training split, as defined in `list_eval_partition.txt`, is used to update the model parameters; validation and test splits are reserved for potential future evaluation. For practical reasons, training was first performed on a subset of the training images (initially 5,000 examples) to keep CPU training time manageable with epochs=5 and batch size=64. Next I included 15000 images in the training set and increased number of epochs to 10.

The generator follows the standard DCGAN design. It takes a 100‑dimensional latent vector sampled from a standard normal distribution and passes it through a series of transposed convolutional (ConvTranspose2d) layers. Each hidden layer increases spatial resolution (from 1×1 up to 64×64) while decreasing the number of feature maps, and is followed by batch normalization and ReLU activations. The final layer outputs a 3‑channel 64×64 image with `tanh` activation so that the pixel values lie in [−1, 1], matching the normalized input space.

The discriminator is a convolutional network that mirrors the generator in reverse. It takes a 3×64×64 image, applies a sequence of strided convolutions to reduce spatial resolution while increasing channel depth, and uses LeakyReLU nonlinearities with batch normalization in the hidden layers. The last layer produces a single logit per image, which is interpreted via `BCEWithLogitsLoss` as the probability of the image being real. Both networks are trained with the Adam optimizer (learning rate 2×10⁻⁴, betas (0.5, 0.999)), following the DCGAN recommendations. During training I track generator and discriminator losses as well as the average discriminator outputs on real and generated images to diagnose the adversarial dynamics.

## Dataset

The experiments in this project are based on the **CelebA aligned and cropped** face dataset. Because CelebA is a large, third‑party dataset, the raw images are not included in the public Git repository to keep the repository size manageable and to respect the dataset’s distribution policy. Instead, only generated samples and diagnostic plots (for example, the image grids under `experiments/samples*` and the curves under `experiments/plots`) are tracked so that readers can inspect representative outputs without downloading the full dataset.

To reproduce the experiments, a user must download CelebA (aligned & cropped) from its official source and extract the images into `data/celeba/img_align_celeba/` under the project root. The official split file `list_eval_partition.txt` should be placed in `data/list_eval_partition.txt`. The training script expects this structure and will automatically use the train/validation/test splits defined in `list_eval_partition.txt` when constructing the data loader.

## Experiments and Results

## TRIAL 1
Training the DCGAN for 5 epochs on a subset of 5,000 aligned CelebA images (64×64 resolution) using batch size 64 and the Adam optimizer (learning rate \(2\times10^{-4}\), betas (0.5, 0.999))
Only images marked as “train” in `list_eval_partition.txt` were used for optimization. During training, I logged losses and discriminator outputs at each step and saved generator outputs for a fixed set of latent vectors after every epoch.

*Training curves.*  
The discriminator loss lossD remains relatively low throughout training, indicating that the discriminator can usually distinguish real CelebA images from generated ones with high confidence. This behavior is expected in our setting: the discriminator is slightly stronger than the generator and quickly learns reliable features for real vs. fake separation. At the same time, the generator loss lossG decreases compared to the very first steps and the visual quality of samples improves over epochs, which shows that the generator still receives meaningful gradients and is able to learn from this strong critic. In other words, a low discriminator loss here does not imply a failed training; instead, it reflects an adversarial game where the discriminator “wins” more often, while the generator gradually produces more realistic faces in response.
![alt text](image.png)

The discriminator output statistics in discriminator_outputs.png complement the loss plots. `D_x` (average \(\sigma(D(x_{\text{real}}))\)) trends toward higher values, which means the discriminator increasingly assigns high “realness” scores to real images. `D_G_z1` (average \(\sigma(D(G(z)))\) when training D) is generally lower, indicating that the discriminator often recognizes generated images as fake. `D_G_z2` (average \(\sigma(D(G(z)))\) when training G) is the quantity the generator tries to push upward; an increase in `D_G_z2` over training suggests that generated images become more convincing to the discriminator. Together, these curves show that the adversarial training is active and that the generator manages to make progress despite a strengthening discriminator.
The gap between D_x and the two D_G_z* curves confirms that the discriminator is generally stronger, while the gradual changes in D_G_z2 over steps reflect the generator’s attempt to improve realism and push its samples toward the “real” side of the discriminator’s decision boundary.
![alt text](image-1.png)


*Evolution of generated images across epochs.*  
Figures experiments/samples/epoch_001.png through experiments/samples/epoch_005.png show grids of 64 generated images produced from the *same* fixed set of noise vectors after each epoch. This allows a direct visual comparison of how the generator improves over time for identical latent inputs.

- **Epoch 1 (Figure: experiments/samples/epoch_001.png)**  
  The outputs are mostly noisy blobs with vague structure. Some images may hint at circular or oval shapes, but clear facial features (eyes, nose, mouth) are largely absent. This reflects an untrained generator that has not yet learned the data distribution.
  ![alt text](image-2.png)

...........

- **Epoch 5 (Figure: experiments/samples/epoch_005.png) – best epoch**  
  This epoch provides the visually best trade‑off between realism and diversity in this run. Faces are more recognizable and more coherent shading. There is variation in hair color, orientation, and background. Compared to earlier epochs, there are fewer purely noisy samples, and the generator appears to have stabilized around a reasonable approximation of the CelebA face distribution at 64×64 resolution. For subsequent inference and qualitative evaluation, I use the generator checkpoint from epoch 5.
  ![alt text](image-3.png)

---
This is the inference for 64 faces: ![alt text](image-4.png)

## TRIAL 2
Training the DCGAN for 10 epochs on a subset of 15,000 aligned CelebA images
From epoch 1 ![alt text](image-5.png)
to epoch 10 ![alt text](image-6.png) although not ideal, but still we have a better generator.
And the inference reuslt is ![alt text](image-7.png). 
The sample grids from epochs 1–10 and the final inference grid for epoch 10 show that the generator now produces clearer, more face‑like images than in Trial 1 (better sharpness, more consistent facial structure). However, many of the 64 faces in the final grid look very similar to each other, suggesting mode collapse: the generator has learned to produce a narrow family of plausible faces that fool the discriminator, but it does not fully explore the diversity of the CelebA distribution. This behavior is typical for DCGAN under limited resources, and it motivates future work such as trying a WGAN/WGAN‑GP variant to improve diversity and reduce mode collapse.

loss curves: ![alt text](image-8.png) and ![alt text](image-10.png)

Compared to Trial 1, the curves are smoother and reflect more training steps, indicating that the adversarial game has had more time to converge. Even though the discriminator remains stronger overall, the generator still receives informative gradients and learns to produce sharper, more coherent faces than in the 5‑epoch run.

## Discussion and Conclusion

The training curves and sample grids together indicate that the DCGAN successfully learned meaningful structure from CelebA under constrained resources and limited number of epochs. The decreasing discriminator loss and evolving `D_x`, `D_G_z1`, and `D_G_z2` values (Figures losses.png and discriminator_outputs.png) show that the adversarial game progresses as expected: the discriminator was initially better at distinguishing real from fake, and the generator responds by improving the realism of its outputs. The sample grids for epochs 1–10 clearly visualize this progression from noise to recognizable faces.

At the same time, the generated faces remain limited by the model capacity (plain DCGAN) and the small effective training set. Artifacts, blurriness, and occasional distortions are visible even at epoch 10. These observations are consistent with the known limitations of DCGAN compared to more modern architectures such as StyleGAN, especially at higher resolutions and for richer datasets. Nonetheless, within the constraints of CPU‑only training and a 64×64 resolution, the final generator checkpoint from epoch 10 demonstrates that the model has captured key aspects of the CelebA face distribution.

Future improvements: more training data/epochs, slightly tuning learning rates and other hyperparameters, or implementing a WGAN variant as your “second” mode.