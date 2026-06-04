import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torchvision
from PIL import Image, ImageDraw
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import random

print("加载模型中...")
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval()
print("模型加载完成")

# 读取图片
img_path = './test_images/test2.jpg'
img = Image.open(img_path).convert('RGB')
original_size = img.size

# 预处理
transform = transforms.Compose([transforms.ToTensor()])
img_tensor = transform(img).unsqueeze(0)

# 推理
print("推理中...")
with torch.no_grad():
    pred = model(img_tensor)

# 提取结果
scores = pred[0]['scores'].numpy()
keep = scores > 0.7  # 置信度阈值
boxes = pred[0]['boxes'][keep].cpu().numpy()
masks = pred[0]['masks'][keep].cpu().numpy()
labels = pred[0]['labels'][keep].cpu().numpy()
scores = scores[keep]

print(f"检测到 {len(boxes)} 个行人")

# 为每个检测结果随机生成颜色
colors = []
for i in range(len(boxes)):
    colors.append((random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))

# 使用 matplotlib 绘制高质量结果
fig, ax = plt.subplots(1, 1, figsize=(12, 10))
ax.imshow(img)

for i, (box, mask, score, color) in enumerate(zip(boxes, masks, scores, colors)):
    # 1. 绘制掩码（半透明，不同颜色）
    mask_array = mask[0] > 0.5
    # 创建彩色掩码
    colored_mask = np.zeros((*mask_array.shape, 4))
    colored_mask[mask_array] = [color[0] / 255, color[1] / 255, color[2] / 255, 0.5]
    ax.imshow(colored_mask)

    # 2. 绘制边界框
    rect = plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                         fill=False, edgecolor=[c / 255 for c in color], linewidth=2)
    ax.add_patch(rect)

    # 3. 添加标签
    ax.text(box[0], box[1] - 5, f'person: {score:.2f}',
            fontsize=10, color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=[c / 255 for c in color], alpha=0.8))

ax.set_title(f'Instance Segmentation Results ({len(boxes)} persons detected)')
ax.axis('off')

plt.tight_layout()
plt.savefig('correct_result.png', dpi=150, bbox_inches='tight')
plt.show()
print("结果已保存到 correct_result.png")