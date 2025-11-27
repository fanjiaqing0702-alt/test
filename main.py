import os
import pathlib


def create_project_structure():
    # 定义项目根目录
    root_dir = "yolo_project"

    # 定义文件夹结构
    directories = [
        "datasets/coco128/images",
        "datasets/coco128/labels",
        "configs",
        "src",
        "runs/detect/train",
        "runs/detect/predict"
    ]

    # 定义文件结构
    files = [
        "datasets/coco128/coco128.yaml",
        "configs/yolov5_config.yaml",
        "configs/yolov8_config.yaml",
        "src/__init__.py",
        "src/model_manager.py",
        "src/utils.py",
        "src/downloader.py",
        "main_controller.ipynb",
        "requirements.txt",
        "README.md"
    ]

    print(f"🚀 开始创建项目结构: {root_dir} ...")

    # 1. 创建文件夹
    for dir_path in directories:
        full_path = os.path.join(root_dir, dir_path)
        try:
            os.makedirs(full_path, exist_ok=True)
            print(f"  [文件夹] 已创建: {full_path}")
        except Exception as e:
            print(f"  [错误] 创建文件夹失败 {full_path}: {e}")

    # 2. 创建空文件
    for file_path in files:
        full_path = os.path.join(root_dir, file_path)
        # 确保文件的父目录存在（防止遗漏定义）
        parent_dir = os.path.dirname(full_path)
        if not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

        try:
            # 创建一个空文件
            with open(full_path, 'w', encoding='utf-8') as f:
                pass
            print(f"  [文件]   已创建: {full_path}")
        except Exception as e:
            print(f"  [错误] 创建文件失败 {full_path}: {e}")

    print("\n✅ 项目目录结构构建完成！")
    print(f"请进入 '{root_dir}' 目录开始您的开发。")


if __name__ == "__main__":
    create_project_structure()