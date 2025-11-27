import os
import glob
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from pathlib import Path


def get_latest_run(search_dir='runs/detect'):
    """
    获取指定目录下最新的训练或推理文件夹路径。
    用于自动找到刚刚跑完的结果。
    """
    # 搜索所有子目录
    dirs = [d for d in glob.glob(f"{search_dir}/*") if os.path.isdir(d)]
    if not dirs:
        return None
    # 按创建时间排序，最新的在最后
    latest_dir = max(dirs, key=os.path.getmtime)
    return latest_dir


def plot_image(image_path, title="Result"):
    """
    在 Jupyter Notebook 中显示图片。
    支持 OpenCV BGR 格式或文件路径。
    """
    plt.figure(figsize=(10, 10))

    if isinstance(image_path, str) or isinstance(image_path, Path):
        if not os.path.exists(image_path):
            print(f"[Error] 图片不存在: {image_path}")
            return
        # 使用 PIL 读取以保证颜色正确
        img = Image.open(image_path)
    else:
        # 假设是 numpy array (OpenCV image)
        img = cv2.cvtColor(image_path, cv2.COLOR_BGR2RGB)

    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.show()


def list_files(directory, ext="jpg"):
    """
    列出指定目录下的特定后缀文件
    """
    return list(Path(directory).glob(f"*.{ext}"))