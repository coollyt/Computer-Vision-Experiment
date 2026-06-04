import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

print("=== VAE 图像生成 ===")

# 参数
batch_size = 128
epochs = 30
latent_dim = 20
lr = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

os.makedirs("images", exist_ok=True)
os.makedirs("save", exist_ok=True)

# 数据加载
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

dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

# ========== VAE 模型 ==========
class VAE(nn.Module):
    def __init__(self, latent_dim=20):
        super().__init__()
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 28*28),
            nn.Tanh()
        )
    
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

def loss_function(recon, x, mu, logvar):
    # 重构损失
    BCE = F.mse_loss(recon, x, reduction='sum')
    # KL 散度
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# 训练
model = VAE(latent_dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

print(f"开始训练 {epochs} 个 epoch...")

for epoch in range(epochs):
    total_loss = 0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
    
    for i, (images, _) in enumerate(pbar):
        images = images.to(device)
        images = images.view(images.size(0), -1)  # 展平
        
        recon, mu, logvar = model(images)
        loss = loss_function(recon, images, mu, logvar)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item()/len(images):.4f}'})
    
    avg_loss = total_loss / len(dataset)
    print(f'Epoch {epoch+1}, Loss: {avg_loss:.4f}')
    
    # 生成图像
    with torch.no_grad():
        z = torch.randn(64, latent_dim).to(device)
        samples = model.decode(z).cpu()
        samples = samples.view(-1, 1, 28, 28)
        save_image(samples, f"images/epoch_{epoch+1}.png", nrow=8, normalize=True)

# 保存模型
torch.save(model.state_dict(), 'save/vae.pth')
print("训练完成！图片保存在 images/ 文件夹")

# 最终生成
with torch.no_grad():
    z = torch.randn(64, latent_dim).to(device)
    samples = model.decode(z).cpu()
    samples = samples.view(-1, 1, 28, 28)
    save_image(samples, "images/final.png", nrow=8, normalize=True)
    print("最终生成图片: images/final.png")