# Synthetic Brain-Glioma MRI Generation with GAN Hybrids

A comparative study of three GAN-based generative models for synthesising realistic brain-glioma MRI slices.
The goal is to address data scarcity and patient-privacy limits in rare-cancer imaging.

| # | Model | Idea in one line |
|---|---|---|
| 1 | **WGAN-GP** (baseline) | ResNet generator and critic trained with Wasserstein loss and gradient penalty |
| 2 | **GAN-VAE** (progressive) | VAE encoder/decoder plus a GAN discriminator, grown progressively 64 → 128 → 256 → 512 px |
| 3 | **Wavelet VAE-GAN** | Same VAE-GAN idea, but every down/up-sampling is a Haar wavelet transform (DWT / inverse DWT) |

All models were trained in PyTorch on an HPC cluster (SLURM, NVIDIA H100 NVL shards).

Authors: Aayush Jha, Tarun Bhutra, Krishna Mehra. Guides: Dr. Tanmoy Hazra, Dr. Rahul Shrivastava.
Department of AI, SVNIT Surat. The full write-up is in [docs/Project_Report.pdf](docs/Project_Report.pdf).

Detailed layer-by-layer architectures, losses and training settings are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Repository structure

```
GAN_Project/
├── README.md
├── requirements.txt
├── data/                             (not in repo, see "Dataset")
│   └── brain_glioma/                 5,000 MRI slices (brain_glioma_0001.jpg … _5000.jpg)
├── src/
│   ├── wgan_gp/
│   │   ├── train_wgan_gp.py          ★ main training (epochs 1–350)
│   │   ├── finetune_wgan_gp.py       fine-tune epochs 351–375 at 10× lower LR
│   │   └── evaluate_wgan_gp.py       FID / LPIPS / SSIM / PSNR for every checkpoint
│   ├── gan_vae/
│   │   ├── train_progressive_gan_vae.py  ★ main training (progressive 64→512, 300 epochs)
│   │   ├── evaluate_gan_vae.py       FID / SSIM / PSNR for every checkpoint
│   │   └── prototypes/               earlier attempts (single-res 512 RGB VAE-GAN, local notebook)
│   └── wavelet_vae_gan/
│       ├── stage1_train.py           ★ base training (V8.4)
│       ├── stage2_retune.py          retune from epoch 50 (V8.6)
│       └── stage3_finetune.py        fine-tune from epoch 90 (V8.7)
├── hpc/                              SLURM submit scripts (one per job type)
├── checkpoints/                      (not in repo: weights exceed GitHub's file-size limit)
│   └── wgan_epoch_350.pth            WGAN-GP G + D + Adam states (133 MB)
├── results/
│   ├── wgan_gp/      metrics/ + samples/ (sample grid every 10 epochs, 1–375)
│   ├── gan_vae/      metrics/ + samples/ (EMA samples per evaluated checkpoint)
│   ├── wavelet_vae_gan/metrics/      metrics extracted from the HPC logs
│   └── logs/                         HPC stdout logs, renamed by what they contain
└── docs/
    ├── Project_Report.pdf
    └── ARCHITECTURE.md
```

★ = the final script for that model.

### Which file did what (training timeline)

| Model | Step | Script | HPC log |
|---|---|---|---|
| WGAN-GP | Train epochs 1–200 | `train_wgan_gp.py` (`EPOCHS=200`) | `wgan_train_ep001-200_job8525.out` |
| | Resume 201–300 | `train_wgan_gp.py` (`EPOCHS=300`) | `wgan_train_ep201-300_job10128.out` |
| | Resume 301–350 | `train_wgan_gp.py` (`EPOCHS=350`) | `wgan_train_ep301-350_job10161.out` |
| | Fine-tune 351–375, LR 2e-6 | `finetune_wgan_gp.py` | `wgan_finetune_ep351-375_job10190.out` |
| | Evaluate checkpoints | `evaluate_wgan_gp.py` | `wgan_eval_*.out` |
| GAN-VAE | Early 512-px baseline | `prototypes/gan_vae_512_baseline.py` | `ganvae_512_baseline_start_job7231.out` |
| | Progressive training 1–300 | `train_progressive_gan_vae.py` | `ganvae_train_ep001-060_partial_job8213.out` |
| | Evaluate all 30 checkpoints | `evaluate_gan_vae.py` | `ganvae_eval_all_checkpoints_job8412.out` |
| Wavelet | Stage 1 base | `stage1_train.py` | `wavelet_stage1_ep021-120_job7802.out` |
| | Stage 2 retune | `stage2_retune.py` | `wavelet_stage2_retune_ep071-100_job7986.out` |
| | Stage 3 fine-tune | `stage3_finetune.py` | `wavelet_stage3_finetune_ep091-110_job8000.out` |

---

## Dataset

- **Source:** Kaggle *Multi Cancer Dataset* (Obuli Sai Naren, 2024, DOI 10.34740/KAGGLE/DSV/9537604), brain-glioma subset.
- **Size:** 5,000 axial MRI slices, 512 × 512 JPEG.
- **Setup:** the images are not included in this repository. Download the dataset from Kaggle and place the brain-glioma
  images in `data/brain_glioma/`.
- **Preprocessing:**
  - Grayscale.
  - Resize to the training resolution (256 for WGAN-GP; 64–512 for GAN-VAE; 512 for wavelet).
  - Normalise to [-1, 1] so the outputs match the generators' `tanh`.
- **Augmentation:** the wavelet model only, with a horizontal flip and ±5° rotation, plus small affine shifts and colour jitter in stages 2–3.
- **Split:**
  - WGAN-GP and GAN-VAE train on all 5,000 images.
  - The wavelet model uses an 80/20 random train/validation split.

---

## Results

### Reported results (project report, Table III)

| Model | FID ↓ | SSIM ↑ | PSNR (dB) ↑ | MS-SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| WGAN-GP | 102.54 | 0.5183 | 16.85 | 0.742 | 0.312 |
| **GAN-VAE** | **78.71** | 0.4188 | 15.39 | 0.812 | **0.257** |
| Wavelet VAE-GAN | 194.21 | **0.6149** | **18.60** | **0.861** | 0.294 |

**Conclusion of the study:**
- **GAN-VAE** gave the best balance of realism and structure (best FID 78.71, at 256 × 256).
- **WGAN-GP** produced visually sharp, natural-looking slices.
- **Wavelet VAE-GAN** trained most stably and scored highest on structural metrics (SSIM, PSNR). Its samples were smoother and less texturally rich, which gave it a higher FID.

### Per-checkpoint metrics available locally

| File | Contents |
|---|---|
| [results/wgan_gp/metrics/wgan_epochs_10_350_metrics.txt](results/wgan_gp/metrics/wgan_epochs_10_350_metrics.txt) | FID / LPIPS / SSIM / PSNR every 10 epochs, 2,048 samples each |
| [results/wgan_gp/metrics/wgan_epochs_355_375_metrics.csv](results/wgan_gp/metrics/wgan_epochs_355_375_metrics.csv) | Same metrics for the fine-tuning phase |
| [results/gan_vae/metrics/gan_vae_eval_results.csv](results/gan_vae/metrics/gan_vae_eval_results.csv) | FID / SSIM / PSNR for each checkpoint, with the resolution it was evaluated at |
| [results/wavelet_vae_gan/metrics/wavelet_eval_from_logs.csv](results/wavelet_vae_gan/metrics/wavelet_eval_from_logs.csv) | FID / IS and reconstruction SSIM / PSNR / LPIPS, extracted from the logs |

The epoch numbers in the WGAN files are 0-indexed. For example, row `349` is the checkpoint file `wgan_epoch_350.pth`.

### Sample grids

- WGAN-GP: `results/wgan_gp/samples/epoch_<N>.png`, with 8 samples upscaled to 512 px.
- GAN-VAE: `results/gan_vae/samples/eval_samples_epoch_<N>.png`, with 16 EMA samples at the checkpoint's resolution.

---

## How to run

```bash
conda create -n gan python=3.10 && conda activate gan
pip install -r requirements.txt
```

1. **Fix the paths first.** Every script has its data, checkpoint and sample paths hard-coded in a config block at the top. They currently point to `/home/tanmoyhazra/gan_project/...` on the HPC.
2. **Run locally:** `python src/wgan_gp/train_wgan_gp.py`, and the same for the other scripts.
3. **Run on SLURM:** `sbatch hpc/train_wgan_gp.sh`.
4. **Resuming:**
   - WGAN-GP and GAN-VAE resume automatically from the newest checkpoint in their checkpoint folder.
   - The wavelet scripts resume only when you pass `--resume`.
5. **Wavelet stages:** run them in order, 1 → 2 → 3. Each stage resumes from the previous stage's checkpoint folder (`RESUME_CHECKPOINT_DIR`).

**Generating images from a trained WGAN-GP checkpoint**

The checkpoint is not in this repository. Train the model first, or get the weights file from the authors.
Then import the `Generator` class from `src/wgan_gp/evaluate_wgan_gp.py`. That file defines the model without starting a training run on import.

```python
ckpt = torch.load("checkpoints/wgan_epoch_350.pth", map_location="cpu", weights_only=False)
G = Generator(); G.load_state_dict(ckpt["generator"]); G.eval()
imgs = G(torch.randn(16, 256))          # [-1, 1], shape 16×1×256×256
```

## Tech stack

PyTorch, torchvision, AMP + TF32, `pytorch_wavelets`, torchmetrics (FID), torch-fidelity (FID/IS), LPIPS,
scikit-image (SSIM/PSNR), Weights & Biases, SLURM on H100.
