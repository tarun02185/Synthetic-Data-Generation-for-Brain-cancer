# Model Architectures

Everything below is read directly from the final scripts in `src/`. Tensor shapes are `C × H × W`, per sample.
The parameter counts were computed from the layer definitions. For WGAN-GP the count checks out against the checkpoint: (G + D) × 4 bytes × 3 (weights + Adam m + Adam v) ≈ 133 MB, which is exactly the size of `wgan_epoch_350.pth`.

| Model | Generator / Decoder | Encoder | Discriminator / Critic | Latent | Train res. | Channels |
|---|---|---|---|---|---|---|
| WGAN-GP | 6.1 M | none | 5.0 M | 256 | 256 (saved at 512) | 1 |
| GAN-VAE | 8.1 M at 64 px → 41.2 M at 512 px | 10.2 M | 6.9 M | 256 | 64 → 128 → 256 → 512 | 1 |
| Wavelet VAE-GAN | 132.7 M | 35.8 M | 35.7 M | 128 | 512 | 3 (gray ×3) |

---

## 1. WGAN-GP (baseline)

Script: `src/wgan_gp/train_wgan_gp.py`

### Pipeline

```
  random noise z (256 numbers)
          │
          ▼
  ┌──────────────────────┐
  │ GENERATOR            │
  │ FC + 5 × ResBlockUp  │
  └──────────────────────┘
          │
          ▼
  fake image 1×256×256          real MRI 1×256×256
          │                            │
          └──────────┬─────────────────┘
                     ▼
          ┌────────────────────────┐
          │ CRITIC                 │
          │ 4 × ResBlockDown + FC  │
          └────────────────────────┘
                     │
                     ▼
        one score per image (no sigmoid)

  Gradient penalty: mix real and fake  x̂ = α·real + (1−α)·fake,
  then push the critic's gradient size at x̂ toward 1:  λ·(‖∇D(x̂)‖ − 1)²
```

### Building blocks

```
ResBlockUp(in, out)                         ResBlockDown(in, out)
  x ─ bilinear ×2 ─┬─ Conv3×3 → GN → LReLU     x ─┬─ Conv3×3 → GN → LReLU
                   │  Conv3×3 → GN               │  Conv3×3 → GN → AvgPool2
                   └─ Conv1×1 (skip) ──(+)→ LReLU └─ Conv1×1 → AvgPool2 ──(+)→ LReLU
```

- GN is GroupNorm with 8 groups.
- LReLU is LeakyReLU with slope 0.2.
- Convolutions have no bias, since normalisation follows them.

### Generator (6.09 M params)

| Layer | Output |
|---|---|
| z | 256 |
| Linear 256 → 16384, reshape | 256 × 8 × 8 |
| ResBlockUp 256 → 256 | 256 × 16 × 16 |
| ResBlockUp 256 → 128 | 128 × 32 × 32 |
| ResBlockUp 128 → 64 | 64 × 64 × 64 |
| ResBlockUp 64 → 32 | 32 × 128 × 128 |
| ResBlockUp 32 → 16 | 16 × 256 × 256 |
| Conv3×3 16 → 1, Tanh | **1 × 256 × 256** |
| (save / eval only) bilinear upsample | 1 × 512 × 512 |

### Critic (5.01 M params)

| Layer | Output |
|---|---|
| input | 1 × 256 × 256 |
| Conv3×3 1 → 32 | 32 × 256 × 256 |
| ResBlockDown 32 → 64 | 64 × 128 × 128 |
| ResBlockDown 64 → 128 | 128 × 64 × 64 |
| ResBlockDown 128 → 256 | 256 × 32 × 32 |
| ResBlockDown 256 → 512 | 512 × 16 × 16 |
| Flatten, Linear 131072 → 1 | **1 (raw Wasserstein score)** |

### Losses

```
L_D = E[D(G(z))] − E[D(x)] + λ_GP · E[(‖∇_x̂ D(x̂)‖₂ − 1)²],   x̂ = α·x + (1−α)·G(z),  α ~ U(0,1)
L_G = − E[D(G(z))]
```

### Training setup

| Setting | Value |
|---|---|
| Optimiser | Adam, LR 2e-5, β = (0.0, 0.9), for both G and D |
| Batch size | 20 |
| λ_GP | 10 |
| n_critic | 1 |
| Epochs | 350 (three HPC jobs), then fine-tune 351–375 at LR 2e-6 (`finetune_wgan_gp.py`) |
| Speed | AMP (`autocast` + `GradScaler`), TF32, `channels_last`, `cudnn.benchmark` |
| Precision of the GP | Computed in **fp32** (autocast disabled), because the double backward is unstable in fp16 |
| `torch.compile` | Off: it does not support the double backward that the GP needs |
| Checkpoints | Every 10 epochs (every 5 during fine-tuning) |
| Sample grid | Fixed noise, so progress can be compared across epochs |

---

## 2. GAN-VAE: progressive-resolution VAE-GAN

Script: `src/gan_vae/train_progressive_gan_vae.py`

### Pipeline

```
  real image x (1×S×S)
          │
          ▼
  ┌──────────────────────────┐
  │ ENCODER                  │
  │ 5 × ResBlockDown         │
  │ + global average pool    │
  └──────────────────────────┘
          │
          ├──► μ        (256 numbers: "centre")
          └──► log σ²   (256 numbers: "spread")
                    │
                    ▼
          z = μ + σ·ε      (ε = random noise; reparameterisation trick)
                    │
                    ▼
  ┌──────────────────────────┐
  │ DECODER = GENERATOR      │
  │ FC + 5 × ResBlockUp      │
  └──────────────────────────┘
                    │
                    ▼
  reconstructed image x̂ (1×S×S)  ◄── compared to x with L1 loss
                    │
       x and x̂ both go into
                    ▼
  ┌──────────────────────────┐
  │ DISCRIMINATOR            │
  │ spectral-norm convs      │
  └──────────────────────────┘
          │                    │
          ▼                    ▼
  16×16 grid of real/fake   4 intermediate feature maps
  scores (hinge loss)       (feature-matching loss)
```

S is the current resolution: 64, then 128, 256, 512. At inference time you skip the encoder: sample `z ~ N(0, I)` and run the decoder.

### Building blocks

These are the same shape as WGAN-GP's blocks, with three differences:
- **InstanceNorm (affine)** replaces GroupNorm.
- **ReLU** replaces LeakyReLU.
- **Nearest-neighbour** upsampling replaces bilinear.

### Encoder (10.15 M params)

It is resolution-agnostic because of the adaptive pool at the end.

| Layer | Output (S = 512) |
|---|---|
| Conv7×7 1 → 64, ReLU | 64 × 512 × 512 |
| ResBlockDown 64 → 64 | 64 × 256 × 256 |
| ResBlockDown 64 → 128 | 128 × 128 × 128 |
| ResBlockDown 128 → 256 | 256 × 64 × 64 |
| ResBlockDown 256 → 512 | 512 × 32 × 32 |
| ResBlockDown 512 → 512 | 512 × 16 × 16 |
| AdaptiveAvgPool(1), flatten | 512 |
| Linear → μ, Linear → log σ² | 256 + 256 |

### Decoder / Generator

Its parameter count grows with resolution because only the FC layer depends on S.

| Layer | Output |
|---|---|
| Linear 256 → 512·(S/32)² , reshape | 512 × S/32 × S/32 |
| ResBlockUp 512 → 512 | 512 × S/16 |
| ResBlockUp 512 → 256 | 256 × S/8 |
| ResBlockUp 256 → 128 | 128 × S/4 |
| ResBlockUp 128 → 64 | 64 × S/2 |
| ResBlockUp 64 → 64 | 64 × S |
| Conv7×7 64 → 1, Tanh | **1 × S × S** |

| S | Decoder params |
|---|---|
| 64 | 8.1 M |
| 128 | 9.7 M |
| 256 | 16.0 M |
| 512 | 41.2 M (the FC alone is 33.6 M) |

### Discriminator (6.95 M params)

It is fully convolutional, so it works at any resolution.

| Layer | Output (S = 512) |
|---|---|
| SN-Conv4×4 s2, 1 → 64 | 64 × 256 × 256 |
| SN-Conv4×4 s2, 64 → 128, LReLU | 128 × 128 × 128 → feature map 1 |
| SN-Conv4×4 s2, 128 → 256, LReLU | 256 × 64 × 64 → feature map 2 |
| SN-Conv4×4 s2, 256 → 512, LReLU | 512 × 32 × 32 → feature map 3 |
| SN-Conv4×4 s2, 512 → 512, LReLU | 512 × 16 × 16 → feature map 4 |
| SN-Conv1×1 512 → 1 | **1 × 16 × 16 patch logits** (PatchGAN-style) |

SN = spectral normalisation.

### Losses

```
L_D  = E[ReLU(1 − D(x))] + E[ReLU(1 + D(x̂))]                          (hinge)
L_EG = 1.0·L1(x̂, x) + w_KL(t)·KL + w_adv(t)·(−E[D(x̂)]) + 0.5·Σ_l L1(D_l(x̂), D_l(x))
KL   = −½ · mean(1 + log σ² − μ² − σ²)
w_KL(t)  = 0.05 · min(1, epoch / 60)                                       (KL warm-up)
w_adv(t) = 0 for epochs ≤ 25 (pure VAE pre-training), then linear ramp to 1.0 over 40 epochs
```

### Progressive-resolution schedule (as coded)

| Epochs | Resolution | Decoder start map |
|---|---|---|
| 1–59 | 64 × 64 | 512 × 2 × 2 |
| 60–129 | 128 × 128 | 512 × 4 × 4 |
| 130–209 | 256 × 256 | 512 × 8 × 8 |
| 210–300 | 512 × 512 | 512 × 16 × 16 |

At each resolution step the script does the following:
1. Saves a frozen copy of the old decoder as `G_prev`.
2. Rebuilds the decoder for the new resolution.
3. Creates a fresh `opt_EG` optimiser and resets the EMA.
4. Reloads the dataset at the new size.
5. Fades the new decoder in over 10 epochs:
   ```
   x̂ = (1 − α) · upsample(G_prev(z)) + α · G_new(z),   α = (epoch − start + 1) / 10
   ```

The encoder and the discriminator are not rebuilt. Adaptive pooling and the fully-convolutional design make them work at any resolution.

### Training setup

| Setting | Value |
|---|---|
| Optimisers | Adam β = (0.5, 0.999); LR_G 2e-4, LR_D 4e-4 (TTUR, so D learns 2× faster) |
| Batch size | 8 |
| EMA | Decoder weights, decay 0.999. Used for sampling and evaluation |
| Checkpoint / eval | Every 10 epochs |
| Evaluation script | `evaluate_gan_vae.py` re-evaluates every checkpoint at its own resolution, with 2,048 samples. It skips the fade-in start epochs 60, 130 and 210 |

---

## 3. Wavelet VAE-GAN

Scripts: `src/wavelet_vae_gan/stage1_train.py`, then `stage2_retune.py`, then `stage3_finetune.py`.

### Core idea: wavelets instead of pooling and interpolation

A one-level **Haar (db1) Discrete Wavelet Transform** splits a `C × H × W` map into four `C × H/2 × W/2` sub-bands:

```
             ┌─ LL  (low-low   : smoothed / coarse structure)
x ── DWT ──> ├─ LH  (horizontal edges)
             ├─ HL  (vertical edges)
             └─ HH  (diagonal detail / fine texture)
```

- **Down-sampling:** DWT, then concatenate the four sub-bands to get `4C × H/2 × W/2`, then convolve. Unlike average-pooling or strided convolutions, the DWT is **lossless and invertible**. The high-frequency detail (tumour edges, texture) stays available to the network rather than being discarded.
- **Up-sampling:** the convolutions predict `4·C_out` channels. These are split into LL / LH / HL / HH, and the **inverse DWT** builds a `C_out × 2H × 2W` output. The generator therefore explicitly synthesises each frequency band.

### Pipeline

```
  real image x (3×512×512, the gray image copied into 3 channels)
          │
          ▼
  ┌───────────────────────────────────┐
  │ ENCODER                           │
  │ Conv + 5 × WaveResBlockDown       │
  │ (each block starts with a DWT)    │
  └───────────────────────────────────┘
          │
          ├──► μ        (128 numbers)
          └──► log σ²   (128 numbers, clamped to [−10, 10])
                    │
                    ▼
               z = μ + σ·ε
                    │
                    ▼
  ┌───────────────────────────────────┐
  │ DECODER                           │
  │ FC + 5 × WaveResBlockUp           │
  │ (each block ends with inverse DWT)│
  └───────────────────────────────────┘
                    │
                    ▼
  reconstructed x̂ (3×512×512)  ◄── compared to x with L1 + LPIPS(VGG)
                    │
       x and x̂ both go into
                    ▼
  ┌───────────────────────────────────┐
  │ DISCRIMINATOR                     │
  │ SN conv + 5 × SN WaveResBlockDown │
  └───────────────────────────────────┘
          │                    │
          ▼                    ▼
  16×16 grid of scores     feature maps → feature-matching loss
```

### Building blocks

```
WaveResBlockDown(in, out)                    WaveResBlockUp(in, out)
  x ─ DWT → [LL|LH|HL|HH] (4·in, H/2)          x ─┬─ Conv3×3 in→4·out → BN → ReLU
       ├─ Conv3×3 4·in→out → BN → LReLU           │  Conv3×3 4·out→4·out → BN
       │  Conv3×3 out→out → BN                    └─ Conv1×1 in→4·out (skip) ─(+)→ ReLU
       └─ Conv1×1 4·in→out (skip) ─(+)→ LReLU      split 4 ways → (LL, [LH,HL,HH]) → inverse DWT → out × 2H
```

In the discriminator, the down blocks use **spectral norm and no BatchNorm**.

### Encoder (35.8 M params, Kaiming init)

| Layer | Output |
|---|---|
| Conv3×3 3 → 64, BN, LReLU | 64 × 512 × 512 |
| WaveDown 64 → 128 | 128 × 256 × 256 |
| WaveDown 128 → 256 | 256 × 128 × 128 |
| WaveDown 256 → 512 | 512 × 64 × 64 |
| WaveDown 512 → 512 | 512 × 32 × 32 |
| WaveDown 512 → 512 | 512 × 16 × 16 |
| AdaptiveAvgPool, Linear → μ, Linear → log σ² | 128 + 128 |

### Decoder (132.7 M params, orthogonal init)

| Layer | Output |
|---|---|
| Linear 128 → 512·16·16, reshape, BN, `2·tanh(·)` | 512 × 16 × 16 |
| WaveUp 512 → 512 | 512 × 32 × 32 |
| WaveUp 512 → 512 | 512 × 64 × 64 |
| WaveUp 512 → 256 | 256 × 128 × 128 |
| WaveUp 256 → 128 | 128 × 256 × 256 |
| WaveUp 128 → 64 | 64 × 512 × 512 |
| Conv3×3 64 → 3, soft clamp `5·tanh(x/5)`, Tanh | **3 × 512 × 512** |

The two `WaveUp 512→512` blocks alone are about 96 M parameters. Their inner conv runs at 2048 channels (4 × 512) before the inverse DWT.

### Discriminator (35.7 M params)

| Layer | Output |
|---|---|
| SN-Conv3×3 3 → 64, LReLU | 64 × 512 × 512 |
| SN-WaveDown 64 → 128 | 128 × 256 × 256 |
| SN-WaveDown 128 → 256 | 256 × 128 × 128 |
| SN-WaveDown 256 → 512 | 512 × 64 × 64 |
| SN-WaveDown 512 → 512 | 512 × 32 × 32 |
| SN-WaveDown 512 → 512 | 512 × 16 × 16 |
| SN-Conv1×1 512 → 1 | **1 × 16 × 16 patch logits** |

Every block output is used for feature matching. Stages 2 and 3 also include the first conv layer's output.

### Losses (stage 1)

```
L_D  = hinge loss (same as GAN-VAE)
L_EG = 20·L1 + 0.1·β(t)·KL + 1.0·(−E[D(x̂)]) + 10·FM + 5·LPIPS_VGG(x, x̂)
β(t) = 1 − 0.99^step          (exponential KL annealing, per batch)
```

### Stability measures

| Measure | Purpose |
|---|---|
| Gradient accumulation (4 steps) | Effective E/G batch of 16 × 4 = 64 |
| Gradient clipping (‖g‖ ≤ 0.5) | Stops exploding updates in E/G |
| Cosine-annealing LR (→ 1e-6) | Smooth decay over the run |
| Weight decay 1e-4 | Regularisation (stage 1 only) |
| log σ² clamped to [−10, 10] | Prevents overflow in exp() |
| NaN / Inf checks | Skip the batch instead of corrupting the weights |
| Bounded activations | `2·tanh` after the FC; soft clamp `5·tanh(x/5)` before the final tanh, to avoid tanh saturation |
| Pre-tanh min / max / mean printed every epoch | Monitors saturation |

### Training stages

| | Stage 1: base (V8.4) | Stage 2: retune (V8.6) | Stage 3: fine-tune (V8.7) |
|---|---|---|---|
| Resumes from | own checkpoints | stage-1 epoch 50 | stage-2 epoch 90 |
| Epochs | up to 100 (+ resume) | 30–50 | 20 |
| LR E/G, LR D | 1e-4, 1e-4 | 1e-4, **2e-4** (TTUR) | 1e-4, 1.5e-4, D LR ×0.95 per epoch |
| λ rec / adv / FM / LPIPS | 20 / 1 / 10 / 5 | 12 / 1.5 / 15 / 10 | 15 / 1.5 / 15 / 10 |
| KL annealing | exponential | linear over 100 epochs | exponential |
| Latent noise (z += 0.03·ε) | none | yes | yes (after epoch 90) |
| Augmentation | flip, rotate ±5° | + translate 5 %, colour jitter | translate 10 %, no jitter |
| Extra logging | W&B | + diversity (pixel variance over 64 samples) | same |

All three stages use Adam with β = (0.0, 0.999), batch size 16, and an 80/20 train/validation split.

### Evaluation, run inside training on the validation split

- **Generation quality:** FID and Inception Score from `torch-fidelity`, comparing 1,024 generated images with validation images (uint8).
- **Reconstruction quality:** SSIM, PSNR and LPIPS between validation images and their encode → decode reconstructions, over 500 images.

---

## Side-by-side summary

| | WGAN-GP | GAN-VAE | Wavelet VAE-GAN |
|---|---|---|---|
| Generator input | random z | z from the encoder (train) or N(0, I) (sample) | same as GAN-VAE |
| Adversarial loss | Wasserstein + GP | hinge | hinge |
| Lipschitz control | gradient penalty | spectral norm | spectral norm |
| Normalisation (G) | GroupNorm | InstanceNorm | BatchNorm |
| Down / up-sampling | AvgPool / bilinear | AvgPool / nearest | **Haar DWT / inverse DWT** |
| Extra losses | none | L1, KL, feature matching | L1, KL, feature matching, LPIPS |
| Resolution strategy | train 256, upsample to 512 | progressive 64 → 512 with fade-in | direct 512 |
| Special tricks | AMP, TF32, fp32 GP | EMA, KL warm-up, adversarial ramp, TTUR | grad accumulation, clipping, cosine LR, KL annealing, latent noise |
