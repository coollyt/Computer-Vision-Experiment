import os
from PIL import Image

def convert_png_to_jpg(folder_path):
    # 确保文件夹路径存在
    if not os.path.exists(folder_path):
        print(f"文件夹路径 {folder_path} 不存在。")
        return

    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        if filename.endswith(".png"):
            # 构建完整的文件路径
            png_path = os.path.join(folder_path, filename)
            jpg_path = os.path.join(folder_path, filename.replace(".png", ".jpg"))

            # 打开 PNG 文件并转换为 JPG
            with Image.open(png_path) as img:
                rgb_img = img.convert('RGB')
                rgb_img.save(jpg_path, "JPEG")
                print(f"已将 {png_path} 转换为 {jpg_path}")
            os.remove(png_path)
# 使用示例
folder_path = ("./JPEGImages")
convert_png_to_jpg(folder_path)
