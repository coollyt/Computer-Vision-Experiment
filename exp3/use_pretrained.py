import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
import numpy as np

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
keep = scores > 0.5
boxes = pred[0]['boxes'][keep].cpu().numpy()
masks = pred[0]['masks'][keep].cpu().numpy()
scores = scores[keep]

print(f"检测到 {len(boxes)} 个行人")

# 创建高清画布（原图大小）
result_img = img.copy()
draw = ImageDraw.Draw(result_img)

# 颜色设置
box_color = (255, 0, 0)  # 红色框
mask_color = (255, 0, 0)  # 红色掩码

# 处理每个检测结果
for i, (box, mask, score) in enumerate(zip(boxes, masks, scores)):
    # 1. 绘制掩码（半透明）
    mask_array = (mask[0] > 0.5).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask_array)
    mask_img = mask_img.resize(original_size, Image.NEAREST)

    # 创建半透明叠加层
    overlay = Image.new('RGBA', original_size, (0, 0, 0, 0))
    overlay_mask = Image.new('L', original_size, 0)
    overlay_mask.paste(mask_img, (0, 0))
    overlay.paste((255, 0, 0, 128), (0, 0), overlay_mask)
    result_img = Image.alpha_composite(result_img.convert('RGBA'), overlay).convert('RGB')

    # 2. 绘制边界框（加粗）
    box = [int(b) for b in box]
    line_width = 3
    for j in range(line_width):
        draw.rectangle([box[0] - j, box[1] - j, box[2] + j, box[3] + j], outline=box_color)

    # 3. 添加置信度标签
    label = f"person: {score:.2f}"
    # 标签背景
    bbox = draw.textbbox((box[0], box[1] - 20), label)
    draw.rectangle(bbox, fill=(0, 0, 0, 180))
    draw.text((box[0], box[1] - 20), label, fill=(255, 255, 255))

# 保存高清结果
result_img.save('high_quality_result.png', quality=95, dpi=(300, 300))
print("高清结果已保存到 high_quality_result.png")

# 也保存原图对比
img.save('original.png')
print("原图已保存到 original.png")

print(f"\n图片尺寸: {original_size}")
print("完成！")