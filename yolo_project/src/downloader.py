import os
import yaml
from ultralytics.utils.downloads import download
from pathlib import Path


def check_and_download_coco128(root_dir='datasets'):
    """
    检查 coco128 是否存在，不存在则下载。
    并自动生成 yaml 配置文件以防止路径错误。
    """
    # 确保 root_dir 是绝对路径，防止 Jupyter 中的相对路径混淆
    root_path = Path(root_dir).resolve()
    dataset_dir = root_path / 'coco128'
    yaml_file = dataset_dir / 'coco128.yaml'

    # 1. 修改检查逻辑：只要 images 文件夹存在，就认为数据已就绪
    images_dir = dataset_dir / 'images'

    if images_dir.exists():
        print(f"[Info] 检测到图片目录: {images_dir}")
        # 检查 yaml 是否存在，不存在则补全
        if not yaml_file.exists():
            print("[Info] 正在自动生成 coco128.yaml 配置文件...")
            create_coco128_yaml(dataset_dir, yaml_file)
        else:
            print("[Info] 配置文件已存在，跳过下载。")

        return str(yaml_file)

    print("[Info] 数据集未找到，准备下载 COCO128...")

    # 2. 下载数据
    url = 'https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip'
    # 下载到 root_dir (e.g., yolo_project/datasets)
    download(url, dir=str(root_path), unzip=True, delete=True)

    # 3. 下载完成后，再次检查并生成 Yaml
    if images_dir.exists():
        print(f"[Success] 数据集已下载: {dataset_dir}")
        create_coco128_yaml(dataset_dir, yaml_file)
        return str(yaml_file)
    else:
        raise FileNotFoundError("[Error] 下载看似完成，但未找到 images 文件夹，请检查网络或解压路径。")


def create_coco128_yaml(dataset_dir, save_path):
    """
    生成 coco128.yaml 文件。
    使用绝对路径，一劳永逸解决 '找不到数据集' 的问题。
    """
    # 获取 dataset_dir 的绝对路径字符串
    abs_path = str(dataset_dir.resolve())

    # 定义 COCO128 的标准配置
    content = {
        'path': abs_path,  # 数据集根目录 (绝对路径)
        'train': 'images/train2017',  # 训练集相对路径
        'val': 'images/train2017',  # 验证集相对路径
        'test': '',  # 测试集 (可选)
        'names': {  # 类别名称映射
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
            5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
            10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
            14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
            20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
            25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
            30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite',
            34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard',
            37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass',
            41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
            46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
            51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
            56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table',
            61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote',
            66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven',
            70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
            75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
            79: 'toothbrush'
        }
    }

    try:
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(content, f, sort_keys=False)
        print(f"[System] 已生成数据集配置文件: {save_path}")
    except Exception as e:
        print(f"[Error] 生成 yaml 失败: {e}")


if __name__ == "__main__":
    # 测试运行
    project_root = Path(__file__).resolve().parents[1]
    check_and_download_coco128(root_dir=str(project_root / 'datasets'))