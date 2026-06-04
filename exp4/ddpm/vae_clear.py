import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

print("=== 高清 VAE 图像生成 ===")

os.makedirs("vae_clear_output", exist_ok=True)

device = torch.device("cpu")
print(f"设备: {device}")

config = {
    "n_epochs": 100,
    "batch_size": 64,
    "lr": 0.001,
    "latent_dim": 128,
}

print(f"配置: {config}")

transform = transforms.Compose([
    transforms.ToTensor(),
])

dataset = datasets.MNIST(
    root='./datasets/',
    train=True,
    download=True,
    transform=transform
)
dataset = torch.utils.data.Subset(dataset, range(10000))
print(f"训练样本: {len(dataset)}")

dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        
        self.fc_mu = nn.Linear(128 * 4 * 4, config["latent_dim"])
        self.fc_logvar = nn.Linear(128 * 4 * 4, config["latent_dim"])
        
        self.decoder_input = nn.Linear(config["latent_dim"], 128 * 4 * 4)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        x = self.encoder(x)
        x_flat = x.view(-1, 128 * 4 * 4)
        mu = self.fc_mu(x_flat)
        logvar = self.fc_logvar(x_flat)
        z = self.reparameterize(mu, logvar)
        
        x_recon = self.decoder_input(z)
        x_recon = x_recon.view(-1, 128, 4, 4)
        x_recon = self.decoder(x_recon)
        return x_recon, mu, logvar

model = VAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

def generate(n=16):
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, config["latent_dim"]).to(device)
        x = model.decoder_input(z)
        x = x.view(-1, 128, 4, 4)
        generated = model.decoder(x)
    model.train()
    return generated

print("\n开始训练...")
for epoch in range(config["n_epochs"]):
    total_loss = 0
    for images, _ in dataloader:
        images = images.to(device)
        
        recon, mu, logvar = model(images)
        
        recon_loss = F.binary_cross_entropy(recon, images, reduction='sum')
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + kl_div
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataset)
    print(f"Epoch {epoch+1}/{config['n_epochs']}, 损失: {avg_loss:.4f}")
    
    if (epoch + 1) % 10 == 0:
        samples = generate(16)
        save_image(samples, f"vae_clear_output/epoch_{epoch+1}.png", nrow=4)
        print(f"保存样本: vae_clear_output/epoch_{epoch+1}.png")

print("\n训练完成！")
final_samples = generate(36)
save_image(final_samples, "vae_clear_output/final.png", nrow=6)
print("保存最终图像: vae_clear_output/final.png")
print("图像保存在 vae_clear_output/ 目录下！")