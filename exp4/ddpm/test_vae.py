import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

print("=== 测试 VAE ===")

os.makedirs("test_output", exist_ok=True)

device = torch.device("cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
])

dataset = datasets.MNIST(root='./datasets/', train=True, download=True, transform=transform)
data = dataset[0][0].unsqueeze(0)
print(f"输入形状: {data.shape}")

class TestNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)
    
    def forward(self, x):
        return self.conv(x)

model = TestNet()
output = model(data)
print(f"输出形状: {output.shape}")

save_image(data, "test_output/input.png")
save_image(output, "test_output/output.png")
print("测试完成！")