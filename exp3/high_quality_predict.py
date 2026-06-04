import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torchvision
from PIL import Image, ImageDraw
from torchvision import transforms
import numpy as np

print("加载模型中...")
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval()

# 测试图片
img = Image.open('./test_images/test2.jpg').convert('RGB')
transform = transforms.Compose([transforms.ToTensor()])
img_tensor = transform(img).unsqueeze(0)

with torch.no_grad():
    pred = model(img_tensor)

scores = pred[0]['scores'].numpy()
keep = scores > 0.5
masks = pred[0]['masks'][keep].cpu().numpy()
boxes = pred[0]['boxes'][keep].cpu().numpy()

print(f"检测到 {len(masks)} 个行人")

# 绘制结果
result = img.copy()
draw = ImageDraw.Draw(result)

for i, (box, mask, score) in enumerate(zip(boxes, masks, scores)):
    # 画框
    box = [int(x) for x in box]
    draw.rectangle(box, outline='red', width=3)
    draw.text((box[0], box[1] - 15), f'person: {score:.2f}', fill='red')

    # 画掩码
    mask_img = Image.fromarray((mask[0] > 0.5).astype(np.uint8) * 255)
    mask_img = mask_img.resize(img.size, Image.NEAREST)
    result.paste((255, 0, 0, 100), (0, 0), mask_img)

result.save('result_hd.png')
print("结果已保存到 result_hd.png")
print("请打开 result_hd.png 查看")