"""
WGAN-GP | FINE-TUNING (epochs 351-375)
Identical model to train_wgan_gp.py; resumes from wgan_epoch_350.pth with LR 2e-6 (10x lower),
checkpoints every 5 epochs.  Original filename: wgan1.py.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils
from tqdm import tqdm
from PIL import Image

# ------------------ 1. CONFIG ------------------
data_dir = "/home/tanmoyhazra/gan_project/data/brain_glioma"
output_dir = "/home/tanmoyhazra/gan_project/wgan_resnet_pytorch_512_output"
generated_dir = os.path.join(output_dir, "generated_images")
checkpoint_dir = os.path.join(output_dir, "checkpoints")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(generated_dir, exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)

# Train at 256; upscale to 512 only for saving
GEN_IMG_SIZE = 256
SAVE_IMG_SIZE = 512

CHANNELS   = 1
BATCH_SIZE = 20
EPOCHS     = 375       # 350 + 25 more fine-tune epochs
LATENT_DIM = 256

LEARNING_RATE = 2e-6   # fine-tuning LR (10x smaller)
BETA_1, BETA_2 = 0.0, 0.9
N_CRITIC = 1
LAMBDA_GP = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

USE_COMPILE = False

# Speed configs
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

print(f"Using device: {DEVICE}")

# ------------------ 2. DATA ------------------
class ImageDataset(Dataset):
    def __init__(self, root, transform=None):
        self.files = []
        for r, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.files.append(os.path.join(r, f))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('L')
        return self.transform(img)

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize(GEN_IMG_SIZE),
    transforms.CenterCrop(GEN_IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

try:
    dataset = ImageDataset(root=data_dir, transform=transform)
    if len(dataset) == 0:
        print(f"Error: No images found in {data_dir}.")
        raise SystemExit

    NUM_WORKERS = 4
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=4 if NUM_WORKERS > 0 else None,
        pin_memory=True,
        drop_last=True
    )
    print(f"Loaded {len(dataset)} images")
except Exception as e:
    print(f"Error loading dataset: {e}")
    raise SystemExit

# ------------------ 3. BLOCKS ------------------
def gn(c): return nn.GroupNorm(8, c)

class ResBlockUp(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.skip  = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.norm1 = gn(out_ch); self.norm2 = gn(out_ch)
        self.act   = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x_up = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        y = self.act(self.norm1(self.conv1(x_up)))
        y = self.norm2(self.conv2(y))
        return self.act(y + self.skip(x_up))

class ResBlockDown(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.skip  = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.norm1 = gn(out_ch); self.norm2 = gn(out_ch)
        self.act   = nn.LeakyReLU(0.2, inplace=True)
        self.pool  = nn.AvgPool2d(2)

    def forward(self, x):
        y = self.act(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        y = self.pool(y)
        return self.act(y + self.pool(self.skip(x)))

# ------------------ 4. MODELS ------------------
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.start_dim = 8
        self.base_ch   = 256
        self.fc = nn.Linear(LATENT_DIM, self.base_ch * self.start_dim * self.start_dim)
        self.blocks = nn.Sequential(
            ResBlockUp(self.base_ch, self.base_ch),
            ResBlockUp(self.base_ch, self.base_ch // 2),
            ResBlockUp(self.base_ch // 2, self.base_ch // 4),
            ResBlockUp(self.base_ch // 4, self.base_ch // 8),
            ResBlockUp(self.base_ch // 8, self.base_ch // 16),
        )
        self.final = nn.Sequential(
            nn.Conv2d(self.base_ch // 16, CHANNELS, 3, 1, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z).view(z.size(0), self.base_ch, self.start_dim, self.start_dim)
        x = self.blocks(x)
        return self.final(x)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        b = 32
        self.init = nn.Conv2d(CHANNELS, b, 3, 1, 1, bias=False)
        self.blocks = nn.Sequential(
            ResBlockDown(b,   b*2),
            ResBlockDown(b*2, b*4),
            ResBlockDown(b*4, b*8),
            ResBlockDown(b*8, b*16),
        )
        self.fc = nn.Linear(b*16*16*16, 1)

    def forward(self, x):
        x = self.init(x)
        x = self.blocks(x)
        return self.fc(x.flatten(1))

# ------------------ 5. GRADIENT PENALTY ------------------
def gradient_penalty(critic, real, fake):
    with torch.amp.autocast(device_type=DEVICE.type, enabled=False):
        b = real.size(0)
        alpha = torch.rand(b, 1, 1, 1, device=DEVICE)
        inter = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
        score = critic(inter)
        grad  = torch.autograd.grad(
            outputs=score, inputs=inter,
            grad_outputs=torch.ones_like(score),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0].view(b, -1)
        return LAMBDA_GP * ((grad.norm(2, dim=1) - 1) ** 2).mean()

# ------------------ 6. INIT ------------------
G, D = Generator().to(DEVICE), Discriminator().to(DEVICE)
G = G.to(memory_format=torch.channels_last)
D = D.to(memory_format=torch.channels_last)

optG = optim.Adam(G.parameters(), lr=LEARNING_RATE, betas=(BETA_1, BETA_2))
optD = optim.Adam(D.parameters(), lr=LEARNING_RATE, betas=(BETA_1, BETA_2))
scaler = torch.amp.GradScaler(DEVICE.type)

start_epoch = 0
g_losses, d_losses = [], []

# ---- Sanity check ----
with torch.no_grad():
    z_test = torch.randn(2, LATENT_DIM, device=DEVICE)
    g_out = G(z_test)
    assert g_out.shape == (2, CHANNELS, GEN_IMG_SIZE, GEN_IMG_SIZE)
    d_out = D(g_out)
    assert d_out.shape == (2, 1)
print("Sanity check passed.")

# ---- Resume training ----
ckpts = [f for f in os.listdir(checkpoint_dir) if f.startswith("wgan_epoch_") and f.endswith(".pth")]
if ckpts:
    latest = max(int(f.split('_')[-1].split('.')[0]) for f in ckpts)
    path = os.path.join(checkpoint_dir, f"wgan_epoch_{latest}.pth")
    print(f"Resuming from {path}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    G.load_state_dict(ckpt['generator'])
    D.load_state_dict(ckpt['discriminator'])
    optG.load_state_dict(ckpt['gen_optimizer'])
    optD.load_state_dict(ckpt['disc_optimizer'])
    start_epoch = ckpt['epoch'] + 1
    g_losses = ckpt.get('g_losses', [])
    d_losses = ckpt.get('d_losses', [])
else:
    print("Starting from scratch.")

fixed_noise = torch.randn(8, LATENT_DIM, device=DEVICE)

# ------------------ 7. TRAIN ------------------
print("Training...")
for epoch in range(start_epoch, EPOCHS):
    epoch_g, epoch_d = [], []
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for real in pbar:
        real = real.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)
        bs = real.size(0)

        # ----- Discriminator -----
        for _ in range(N_CRITIC):
            z = torch.randn(bs, LATENT_DIM, device=DEVICE)
            with torch.amp.autocast(device_type=DEVICE.type):
                fake = G(z)
                cr = D(real).view(-1)
                cf = D(fake.detach()).view(-1)
            gp = gradient_penalty(D, real, fake.detach())
            loss_d = -(cr.mean() - cf.mean()) + gp

            optD.zero_grad(set_to_none=True)
            scaler.scale(loss_d).backward()
            scaler.step(optD); scaler.update()
            epoch_d.append(loss_d.item())

        # ----- Generator -----
        z = torch.randn(bs, LATENT_DIM, device=DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type):
            fake = G(z)
            cf = D(fake).view(-1)
            loss_g = -cf.mean()

        optG.zero_grad(set_to_none=True)
        scaler.scale(loss_g).backward()
        scaler.step(optG); scaler.update()
        epoch_g.append(loss_g.item())

        pbar.set_postfix({'D': float(np.mean(epoch_d[-1:])), 'G': float(np.mean(epoch_g[-1:]))})

    g_losses.append(float(np.mean(epoch_g)))
    d_losses.append(float(np.mean(epoch_d)))
    print(f"\nEpoch {epoch+1}/{EPOCHS} | D: {d_losses[-1]:.4f} | G: {g_losses[-1]:.4f}")

    # ----- Save every 5 epochs -----
    if (epoch + 1) % 5 == 0:
        ckpt_path = os.path.join(checkpoint_dir, f"wgan_epoch_{epoch+1}.pth")
        torch.save({
            'epoch': epoch,
            'generator': G.state_dict(),
            'discriminator': D.state_dict(),
            'gen_optimizer': optG.state_dict(),
            'disc_optimizer': optD.state_dict(),
            'g_losses': g_losses,
            'd_losses': d_losses,
        }, ckpt_path)
        print(f"Checkpoint saved: {ckpt_path}")

        try:
            with torch.no_grad(), torch.amp.autocast(device_type=DEVICE.type):
                fakes = G(fixed_noise).detach().cpu()
            fakes_up = F.interpolate(fakes, size=SAVE_IMG_SIZE, mode='bilinear', align_corners=False)
            img = (fakes_up.clamp(-1, 1) + 1) / 2.0
            utils.save_image(img, os.path.join(generated_dir, f"epoch_{epoch+1}.png"), nrow=4)
        except Exception as e:
            print(f"Image save failed at epoch {epoch+1}: {e}")

# ------------------ 8. LOSS PLOT ------------------
plt.figure()
plt.plot(d_losses, label='Discriminator')
plt.plot(g_losses, label='Generator')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend()
plt.title('WGAN-GP (AMP) 256->512')
plt.savefig(os.path.join(output_dir, "training_loss_graph.png"))
plt.close()

print(f"\nTraining complete! Checkpoints and images saved in: {output_dir}")
