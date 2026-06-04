import os
from shutil import copy, rmtree
import random
def mk_file(file_path: str):
    if os.path.exists(file_path):
        # 如果文件夹存在，则先删除原文件夹再重新创建
        rmtree(file_path)
    os.makedirs(file_path)
def main():
    # 保证随机可复现
    random.seed(0)
    # 将数据集中10%的数据划分到验证集中
    split_rate = 0.1
    # ========== 设置图片路径 ==========
    # 指向 flower_photos 文件夹（解压后的图片所在位置）
    origin_flower_path = r"C:\上机code计算机视觉\exp1\dataset\flower_data\flower_photos"
    # =================================
    # 检查路径是否存在
    if not os.path.exists(origin_flower_path):
        print(f"错误：路径不存在 - {origin_flower_path}")
        print("请先解压 flower_photos.tgz 到该目录")
        return
    # 获取所有类别文件夹（daisy, dandelion, roses, sunflowers, tulips）
    flower_class = [cla for cla in os.listdir(origin_flower_path)
                    if os.path.isdir(os.path.join(origin_flower_path, cla))]
    if not flower_class:
        print(f"错误：在 {origin_flower_path} 中没有找到类别文件夹")
        print("请确保 flower_photos 文件夹内包含 daisy, dandelion 等子文件夹")
        return
    print(f"找到的类别：{flower_class}")
    # 获取当前脚本所在目录（dataset 目录）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 建立保存训练集的文件夹
    train_root = os.path.join(current_dir, "train")
    mk_file(train_root)
    for cla in flower_class:
        mk_file(os.path.join(train_root, cla))
    # 建立保存验证集的文件夹
    val_root = os.path.join(current_dir, "val")
    mk_file(val_root)
    for cla in flower_class:
        mk_file(os.path.join(val_root, cla))
    # 开始划分数据集
    for cla in flower_class:
        cla_path = os.path.join(origin_flower_path, cla)
        images = os.listdir(cla_path)
        num = len(images)
        # 随机采样验证集的索引
        eval_index = random.sample(images, k=int(num * split_rate))
        for index, image in enumerate(images):
            if image in eval_index:
                # 复制到验证集
                image_path = os.path.join(cla_path, image)
                new_path = os.path.join(val_root, cla)
                copy(image_path, new_path)
            else:
                # 复制到训练集
                image_path = os.path.join(cla_path, image)
                new_path = os.path.join(train_root, cla)
                copy(image_path, new_path)
            print("\r[{}] processing [{}/{}]".format(cla, index + 1, num), end="")
        print()
    print("processing done!")
if __name__ == '__main__':
    main()

