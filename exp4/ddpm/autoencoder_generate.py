import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

print("=== 卷积自编码器图像生成 ===")

os.makedirs("ae_output", exist_ok=True)

device = torch.device("cpu")
print(f"设备: {device}")

config = {
    "n_epochs": 30,
    "batch_size": 32,
    "lr": 1e-3,
    "latent_dim": 128,
}

print(f"配置: {config}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = datasets.FashionMNIST(
    root='./datasets/',
    train=True,
    download=True,
    transform=transform
)
dataset = torch.utils.data.Subset(dataset, range(5000))
print(f"训练样本: {len(dataset)}")

dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, config["latent_dim"]),
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(config["latent_dim"], 128 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (128, 7, 7)),
            
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Tanh(),
        )
    
    def forward(self, x):
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return recon, latent

model = Autoencoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
criterion = nn.MSELoss()

print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

def generate(n=16):
    model.eval()
    with torch.no_grad():
        latent = torch.randn(n, config["latent_dim"]).to(device)
        generated = model.decoder(latent)
    model.train()
    return generated

print("\n开始训练...")
for epoch in range(config["n_epochs"]):
    total_loss = 0
    for batch_idx, (images, _) in enumerate(dataloader):
        images = images.to(device)
        
        recon, _ = model(images)
        loss = criterion(recon, images)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{config['n_epochs']}, 损失: {avg_loss:.6f}")
    
    samples = generate(16)
    save_image(samples, f"ae_output/epoch_{epoch+1}.png", nrow=4, normalize=True)

print("\n训练完成！")
final_samples = generate(36)
save_image(final_samples, "ae_output/final.png", nrow=6, normalize=True)
print("图像保存在 ae_output/ 目录下！")