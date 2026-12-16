# Detecting AI-Generated Images: Does a Detector Generalize to an Unseen Generator?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tunaparlak0/ai-image-detector-generalization/blob/main/ai_image_detection.ipynb)

A deep learning course project in computer vision. We train two detectors that classify small images as **real** or **AI-generated** on the CIFAKE benchmark. We then test them on fakes from a generator they have never seen: SD-Turbo images that we generate ourselves and convert to the CIFAKE format.

![SD-Turbo images vs. CIFAKE fakes](figures/generated_examples.png)
<sub>Top: SD-Turbo outputs (512 × 512). Middle: the same images in CIFAKE format (32 × 32 JPEG). Bottom: CIFAKE fakes made with Stable Diffusion 1.4.</sub>

## Key findings

- **Both detectors are near-perfect on CIFAKE:** 97.3 % accuracy for a small CNN trained from scratch and 99.2 % for a fine-tuned Vision Transformer.
- **Both break down on the unseen generator:** only 52 % (CNN) and 41 % (ViT) of the SD-Turbo fakes are detected. Almost all errors are new fakes accepted as real.
- **The best in-distribution model generalizes worst:** the ViT beats the CNN on CIFAKE but falls behind it on SD-Turbo, and it is more over-confident in its mistakes.
- **A few examples fix most of it:** fine-tuning on 200 SD-Turbo images restores about 95 % accuracy. The cost is 1.4–2.3 points on CIFAKE, mostly from more false alarms on real images.

## Results

| Model | CIFAKE accuracy | SD-Turbo accuracy | SD-Turbo FAKE recall | SD-Turbo ROC-AUC |
|---|---|---|---|---|
| CNN (from scratch) | 97.3 % | 74.5 % | 51.7 % | 0.938 |
| ViT-Small/16 (fine-tuned) | **99.2 %** | 70.1 % | 40.9 % | 0.949 |
| CNN + few-shot adaptation | 95.0 % | 94.3 % | 94.6 % | 0.985 |
| ViT + few-shot adaptation | 97.9 % | **95.3 %** | 94.9 % | 0.992 |

The SD-Turbo test set is balanced: 800 SD-Turbo fakes and 800 real CIFAKE test images. All numbers come from a single run on a Colab T4 GPU.

![Accuracy, FAKE recall and ROC-AUC before and after adaptation](figures/summary_metrics.png)

## Why do the detectors fail?

CIFAKE fakes carry extra high-frequency energy compared with real images, which is a trace of how they were generated. After the same 32 × 32 / JPEG processing, SD-Turbo fakes do not show this excess: at high frequencies their spectrum is close to that of real images. A detector that relies on this cue sees them as real.

![Radial frequency spectrum](figures/spectrum_profile.png)

The score distributions show the two sides of the failure. ROC-AUC stays around 0.94–0.95, so part of the drop is a threshold problem. At the same time, many SD-Turbo fakes get a p(FAKE) close to 0, which means they are confidently classified as real.

![Predicted p(FAKE) distributions](figures/score_distributions.png)

## Method

- **Data:** [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) (Bird & Lotfi, 2024) contains 120,000 RGB images of 32 × 32 pixels: 60,000 real CIFAR-10 photos and 60,000 Stable Diffusion 1.4 fakes. We split it into 90,000 train, 10,000 validation (a stratified share of the official training set) and 20,000 test images.
- **Models:**
  - a small CNN trained from scratch: three convolutional blocks, 0.29 M parameters;
  - ViT-Small/16 (`vit_small_patch16_224.augreg_in21k_ft_in1k`, timm), pretrained on ImageNet-21k and fine-tuned at 224 × 224, 22 M parameters.
- **Training:** AdamW, a one-cycle learning-rate schedule, mixed precision, and early stopping on the validation loss.
- **Unseen generator:** We generate 1,000 SD-Turbo images from prompts that name the CIFAR-10 classes. They are downscaled to 32 × 32 and saved with the same JPEG settings as the CIFAKE files: quality 75 and 4:2:0 subsampling, estimated from the files' quantization tables. 800 images are used for testing and 200 for adaptation.
- **Analysis:** Fourier spectra, Grad-CAM, score distributions, and few-shot adaptation with replay of old data.

## Run it

- **Colab (recommended):** Click the badge above, select *Runtime → Change runtime type → T4 GPU*, then *Run all*. A full run takes about 27 minutes on a T4. Set `QUICK_RUN = True` in the configuration cell for a short functional test.
- **Locally:** You need an NVIDIA GPU. Run `pip install -r requirements.txt` and then the notebook. The dataset is downloaded automatically with `kagglehub`.
- **Tested with:** PyTorch 2.14.1 (CUDA 13.0), timm 1.0.31 and NumPy 2.4.6 on a Colab T4 in December 2026.

## Repository contents

| File | Content |
|---|---|
| `ai_image_detection.ipynb` | The full notebook with all outputs: dataset, models, training, evaluation, generalization experiment, discussion |
| `figures/` | Figures used in this README, exported from the notebook |
| `requirements.txt` | Python dependencies |
| `LICENSE` | Copyright notice: all rights reserved |

## Limitations

The experiments use 32 × 32 images and a single unseen generator, and each configuration was trained once. The exact downscaling method behind CIFAKE is unknown, so part of the measured shift may come from image processing rather than from the generator itself. See Section 7.2 of the notebook for details.

## Data and model terms

The license of this repository covers only our own code and content. The third-party material below is not covered by it and remains under the terms of its original publishers.

- **CIFAKE** is **not** included in this repository. It is downloaded from [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) and is subject to its own terms. Its real images come from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009).
- **SD-Turbo:** the SD-Turbo images are generated at run time and are **not** included. SD-Turbo is released by Stability AI under its own license; see the [model card](https://huggingface.co/stabilityai/sd-turbo).
- **Pretrained weights:** the ViT-Small/16 weights (`vit_small_patch16_224.augreg_in21k_ft_in1k`) are downloaded through [timm](https://github.com/huggingface/pytorch-image-models) at run time and are not included.
- **Images in figures and outputs:** CIFAKE and SD-Turbo images shown in `figures/` (for example `generated_examples.png`) and in the notebook outputs stay under the terms of their original sources.

## Authors

Tuna Parlak · İbrahim Yılmaz · Arda Timuçin Acar. Deep Learning course project, December 2026.

## License

Copyright © 2026 Tuna Parlak, İbrahim Yılmaz, Arda Timuçin Acar. **All rights reserved.** The repository is public for viewing only; no part of it may be used, copied, modified or distributed without our prior written permission. See [LICENSE](LICENSE).

## Main references

- Bird & Lotfi (2024). *CIFAKE: Image classification and explainable identification of AI-generated synthetic images.* IEEE Access.
- Dosovitskiy et al. (2021). *An image is worth 16×16 words: Transformers for image recognition at scale.* ICLR.
- Sauer et al. (2023). *Adversarial diffusion distillation.* arXiv:2311.17042.
- Selvaraju et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV.
- Ojha, Li & Lee (2023). *Towards universal fake image detectors that generalize across generative models.* CVPR.

The full reference list is in the notebook.
