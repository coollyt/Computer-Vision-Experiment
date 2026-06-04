import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

print("=== VAE 调试版 ===")

output_dir = "vae_debug_output"
os.makedirs(output_dir, exist_ok=True)
print(f"输出目录: {output_dir}")

device = torch.device("cpu")
print(f"设备: {device}")

config = {
    "n_epochs": 5,
    "batch_size": 8,
    "lr": 0.001,
    "latent_dim": 32,
}

print(f"配置: {config}")

transform = transforms.Compose([
    transforms.ToTensor(),
])

print("加载数据...")
dataset = datasets.MNIST(
    root='./datasets/',
    train=True,
    download=True,
    transform=transform
)
dataset = torch.utils.data.Subset(dataset, range(100))
print(f"训练样本: {len(dataset)}")

class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc_mu = nn.Linear(128, config["latent_dim"])
        self.fc_logvar = nn.Linear(128, config["latent_dim"])
        
        self.fc3 = nn.Linear(config["latent_dim"], 128)
        self.fc4 = nn.Linear(128, 256)
        self.fc5 = nn.Linear(256, 784)
    
    def encode(self, x):
        x = x.view(-1, 784)
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        return self.fc_mu(h2), self.fc_logvar(h2)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        h4 = F.relu(self.fc4(h3))
        return torch.sigmoid(self.fc5(h4)).view(-1, 1, 28, 28)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

model = VAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

def generate(n=4):
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, config["latent_dim"]).to(device)
        generated = model.decode(z)
    model.train()
    return generated

print("\n开始训练...")
for epoch in range(config["n_epochs"]):
    total_loss = 0
    for i in range(len(dataset) // config["batch_size"]):
        images = torch.stack([dataset[j][0] for j in range(i*config["batch_size"], (i+1)*config["batch_size"])])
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
    
    samples = generate(4)
    save_path = f"{output_dir}/epoch_{epoch+1}.png"
    save_image(samples, save_path, nrow=2)
    print(f"保存样本: {save_path}")
    print(f"样本形状: {samples.shape}, 样本范围: [{samples.min():.3f}, {samples.max():.3f}]")

print("\n训练完成！")
final_samples = generate(9)
save_path = f"{output_dir}/final.png"
save_image(final_samples, save_path, nrow=3)
print(f"保存最终图像: {save_path}")
print("检查 vae_debug_output/ 目录！")