import torch
from torchvision.utils import save_image
import os

print("=== 简单测试 ===")

os.makedirs("simple_test_output", exist_ok=True)

img = torch.randn(4, 1, 28, 28)
print(f"生成随机图像形状: {img.shape}")

save_image(img, "simple_test_output/test.png", nrow=2, normalize=True)
print("保存成功！")