"""
放在 exp2 文件夹里，独立训练 coco128
coco128 直接解压在 exp2 目录下
"""

from ultralytics import YOLO
import os

# 切换到 exp2 目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ========== 配置 ==========
DATA_YAML = "coco128/coco128.yaml"  # 路径改成这样
MODEL = "yolov8n.pt"
EPOCHS = 10
BATCH_SIZE = 16


# =========================

def main():
    # 检查文件是否存在
    if not os.path.exists(DATA_YAML):
        print(f"❌ 找不到 {DATA_YAML}")
        print("请确认 coco128 文件夹在 exp2 目录下")
        return

    print(f"✅ 找到配置文件: {DATA_YAML}")

    # 加载模型
    model = YOLO(MODEL)

    # 训练
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=640,
        device='cpu',  # 用GPU，CPU则改'cpu'
        pretrained=True,
        patience=10,
        save=True
    )

    print("✅ 训练完成！结果在 runs/detect/train/")


if __name__ == "__main__":
    main()