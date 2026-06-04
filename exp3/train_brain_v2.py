"""
脑肿瘤MRI图像分割 - 基于Mask R-CNN
适配文件命名规则：t_X.tif 为原图，t_X_m.tif 为掩码
"""

import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import matplotlib.pyplot as plt


# ==================== 1. 数据集类 ====================
class BrainTumorDataset(Dataset):
    def __init__(self, data_dir):
        """
        data_dir: 包含 .tif 文件的文件夹路径
        文件命名规则：t_X.tif 为原图，t_X_m.tif 为掩码
        """
        self.data_dir = data_dir
        # 获取所有原图文件（不以 _m 或 _a 结尾的 .tif 文件）
        all_files = os.listdir(data_dir)
        self.images = []
        for f in all_files:
            if f.endswith('.tif') and not f.endswith('_m.tif') and not f.endswith('_a.tif') and not f.endswith(
                    '_a_m.tif'):
                # 排除掩码和增强图像
                if '_m' not in f and '_a' not in f:
                    self.images.append(f)
        self.images = sorted(self.images)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        # 原图路径
        img_path = os.path.join(self.data_dir, img_name)
        # 对应的掩码路径：将 .tif 替换为 _m.tif
        base_name = img_name.replace('.tif', '')
        mask_name = base_name + '_m.tif'
        mask_path = os.path.join(self.data_dir, mask_name)

        # 读取图片
        image = Image.open(img_path).convert("RGB")

        # 读取掩码
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert("L")
            mask = np.array(mask)
            # 二值化：肿瘤区域为1，背景为0
            mask_binary = (mask > 128).astype(np.uint8)
        else:
            # 如果没有掩码，创建全0掩码
            print(f"警告：找不到掩码文件 {mask_path}")
            mask_binary = np.zeros((image.height, image.width), dtype=np.uint8)

        # 获取肿瘤区域的边界框
        if mask_binary.sum() > 0:
            y_indices, x_indices = np.where(mask_binary == 1)
            x1, x2 = np.min(x_indices), np.max(x_indices)
            y1, y2 = np.min(y_indices), np.max(y_indices)
            boxes = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)
            labels = torch.tensor([1], dtype=torch.int64)
            masks_tensor = torch.from_numpy(mask_binary).unsqueeze(0)
        else:
            # 没有肿瘤的图片（可能是正常图像）
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks_tensor = torch.zeros((0, mask_binary.shape[0], mask_binary.shape[1]), dtype=torch.uint8)

        # 保存原始尺寸
        orig_w, orig_h = image.size

        # 调整图片大小
        resize = transforms.Resize((256, 256))
        image = resize(image)

        # 转换为tensor
        to_tensor = transforms.ToTensor()
        image = to_tensor(image)

        # 调整mask大小
        if len(masks_tensor) > 0:
            masks_tensor = transforms.Resize((256, 256))(masks_tensor.float()).byte()

        # 调整边界框坐标
        if len(boxes) > 0:
            scale_x = 256 / orig_w
            scale_y = 256 / orig_h
            boxes[:, 0] = boxes[:, 0] * scale_x
            boxes[:, 2] = boxes[:, 2] * scale_x
            boxes[:, 1] = boxes[:, 1] * scale_y
            boxes[:, 3] = boxes[:, 3] * scale_y

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks_tensor,
            "image_id": torch.tensor([idx]),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) > 0 else torch.tensor([]),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64)
        }

        return image, target

    def __len__(self):
        return len(self.images)


# ==================== 2. 创建模型 ====================
def get_model(num_classes=2):
    model = maskrcnn_resnet50_fpn(pretrained=True)

    # 修改分类头
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # 修改掩码头
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)

    return model


# ==================== 3. 训练函数 ====================
def train_model(model, train_loader, device, epochs=5):
    model.train()
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            total_loss += losses.item()

            if batch_idx % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Batch {batch_idx}, Loss: {losses.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1} 完成，平均Loss: {avg_loss:.4f}")

        os.makedirs("checkpoints_brain", exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints_brain/tumor_model_epoch_{epoch + 1}.pth")

    return model


# ==================== 4. 预测函数 ====================
def predict_tumor(model, image_path, device, threshold=0.5):
    model.eval()

    image = Image.open(image_path).convert("RGB")
    original_size = image.size

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(image_tensor)

    pred = predictions[0]
    scores = pred['scores'].cpu().numpy()
    keep = scores > threshold

    boxes = pred['boxes'][keep].cpu().numpy()
    masks = pred['masks'][keep].cpu().numpy()
    scores = scores[keep]

    masks_resized = []
    for mask in masks:
        mask_img = Image.fromarray((mask[0] > 0.5).astype(np.uint8) * 255)
        mask_img = mask_img.resize(original_size, Image.NEAREST)
        masks_resized.append(np.array(mask_img))

    return boxes, scores, masks_resized


# ==================== 5. 可视化 ====================
def visualize_result(image_path, boxes, masks, scores, save_path="tumor_result.png"):
    image = Image.open(image_path)
    fig, axes = plt.subplots(1, max(len(masks), 1) + 1, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original MRI Image")
    axes[0].axis('off')

    if len(masks) == 0:
        axes[1].imshow(image)
        axes[1].set_title("No Tumor Detected")
        axes[1].axis('off')
    else:
        for i, (box, mask, score) in enumerate(zip(boxes, masks, scores)):
            ax = axes[i + 1] if len(masks) > 1 else axes[1]
            ax.imshow(image)
            ax.imshow(mask, alpha=0.5, cmap='Reds')
            rect = plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                 fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)
            ax.set_title(f"Tumor (score: {score:.2f})")
            ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    print(f"结果已保存到 {save_path}")


# ==================== 6. 主程序 ====================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # ===== 数据集路径 =====
    DATA_DIR = "Segmentation/Tumor"

    # 检查路径
    if not os.path.exists(DATA_DIR):
        print(f"错误：找不到 {DATA_DIR}")
        return

    # 统计文件数量
    tif_files = [f for f in os.listdir(DATA_DIR) if
                 f.endswith('.tif') and not f.endswith('_m.tif') and not f.endswith('_a.tif')]
    print(f"找到 {len(tif_files)} 张原始图片")

    # 创建数据集
    dataset = BrainTumorDataset(DATA_DIR)

    def collate_fn(batch):
        return tuple(zip(*batch))

    # 只使用前100张进行快速测试（可以修改）
    from torch.utils.data import Subset
    if len(dataset) > 100:
        dataset = Subset(dataset, range(100))
        print(f"使用前100张图片进行快速训练")

    train_loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

    print(f"数据集大小: {len(dataset)} 张图片")

    # 创建模型
    model = get_model()

    # 训练
    print("开始训练...")
    model = train_model(model, train_loader, device, epochs=3)  # 先用3个epoch测试

    # 测试预测
    if len(tif_files) > 0:
        test_img_path = os.path.join(DATA_DIR, tif_files[0])
        print(f"\n测试图片: {test_img_path}")

        boxes, scores, masks = predict_tumor(model, test_img_path, device, threshold=0.5)

        if len(masks) > 0:
            visualize_result(test_img_path, boxes, masks, scores)
        else:
            print("未检测到肿瘤")


if __name__ == "__main__":
    main()