import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

print("=== 简易 VAE ===")

os.makedirs("vae_simple_output", exist_ok=True)

device = torch.device("cpu")
print(f"设备: {device}")

config = {
    "n_epochs": 20,
    "batch_size": 16,
    "lr": 1e-3,
    "latent_dim": 32,
}

print(f"配置: {config}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = datasets.MNIST(
    root='./datasets/',
    train=True,
    download=True,
    transform=transform
)
dataset = torch.utils.data.Subset(dataset, range(1000))
print(f"训练样本: {len(dataset)}")

dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

class SimpleVAE(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        self.fc_mu = nn.Linear(32 * 7 * 7, config["latent_dim"])
        self.fc_logvar = nn.Linear(32 * 7 * 7, config["latent_dim"])
        
        self.decoder_input = nn.Linear(config["latent_dim"], 32 * 7 * 7)
        
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Tanh(),
        )
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        x = self.encoder(x)
        x_flat = x.view(-1, 32 * 7 * 7)
        mu = self.fc_mu(x_flat)
        logvar = self.fc_logvar(x_flat)
        z = self.reparameterize(mu, logvar)
        
        x_recon = self.decoder_input(z)
        x_recon = x_recon.view(-1, 32, 7, 7)
        x_recon = self.decoder(x_recon)
        return x_recon, mu, logvar

model = SimpleVAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

def generate(n=4):
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, config["latent_dim"]).to(device)
        x = model.decoder_input(z)
        x = x.view(-1, 32, 7, 7)
        generated = model.decoder(x)
    model.train()
    return generated

print("\n开始训练...")
for epoch in range(config["n_epochs"]):
    total_loss = 0
    for images, _ in dataloader:
        images = images.to(device)
        
        recon, mu, logvar = model(images)
        recon_loss = F.mse_loss(recon, images, reduction='sum')
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + kl_div
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataset)
    print(f"Epoch {epoch+1}/{config['n_epochs']}, 损失: {avg_loss:.4f}")
    
    samples = generate(4)
    save_image(samples, f"vae_simple_output/epoch_{epoch+1}.png", nrow=2, normalize=True)

print("\n训练完成！")
final_samples = generate(9)
save_image(final_samples, "vae_simple_output/final.png", nrow=3, normalize=True)
print("图像保存在 vae_simple_output/ 目录下！")