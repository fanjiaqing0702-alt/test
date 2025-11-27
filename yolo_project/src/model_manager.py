from ultralytics import YOLO
import os
import shutil
from pathlib import Path


class YOLOProcessor:
    def __init__(self, model_name='yolov8n.pt', model_dir='models'):
        """
        model_name: 模型名称 (e.g., 'yolov8n.pt') 或 路径
        model_dir: 权重文件存放的默认目录
        """
        self.model_name = model_name
        self.model_dir = model_dir
        self.model = None

        # 确保模型目录存在
        os.makedirs(self.model_dir, exist_ok=True)

        self._load_model()

    def _load_model(self):
        """加载模型，优先查找 models 文件夹，并处理自动下载文件的归档"""
        print(f"[System] 正在加载模型: {self.model_name} ...")

        # 1. 构建 models 目录下的完整路径
        # 假设用户传入 'yolov8n.pt'，我们需要看 'models/yolov8n.pt' 是否存在
        local_model_path = os.path.join(self.model_dir, self.model_name)

        try:
            if os.path.exists(local_model_path):
                # A. 如果 models/ 下有这个文件，直接加载
                print(f"[Info] 从本地目录加载权重: {local_model_path}")
                self.model = YOLO(local_model_path)
            else:
                # B. 如果 models/ 下没有，尝试直接加载 (Ultralytics 会自动下载到当前根目录)
                print(f"[Info] 本地未找到，尝试自动下载或加载系统路径: {self.model_name}")
                self.model = YOLO(self.model_name)

                # C. [优化] 自动整理功能
                # 如果 ultralytics 下载了文件到根目录，我们将它移动到 models/ 文件夹以保持整洁
                root_model_path = self.model_name  # 下载后的文件通常就在根目录
                if os.path.exists(root_model_path) and not os.path.exists(local_model_path):
                    print(f"[System] 检测到新下载的模型，正在移动到 {self.model_dir} 文件夹...")
                    shutil.move(root_model_path, local_model_path)
                    # 重新加载移动后的模型以更新路径引用
                    self.model = YOLO(local_model_path)

            print(f"[Success] 模型加载成功!")

        except Exception as e:
            print(f"[Error] 模型加载失败: {e}")
            raise

    def switch_model(self, new_model_name):
        """切换模型版本"""
        if new_model_name == self.model_name:
            print("[Info] 当前已是该模型，无需切换。")
            return

        self.model_name = new_model_name
        self._load_model()

    def train(self, data_yaml, config_dict):
        """执行训练"""
        if not self.model:
            raise ValueError("模型未初始化")

        print(f"[System] 开始训练... 配置: {config_dict}")

        # --- 【修复关键点】 ---
        # 从配置字典中移除 ultralytics 不识别的自定义参数
        # 这样 yaml 里写了 project_name 记录信息也不会报错了
        # pop(key, None) 表示如果 key 存在则移除并返回，不存在则什么也不做
        config_dict.pop('project_name', None)
        # --------------------

        project_dir = 'runs/detect'
        # 从完整路径中提取纯文件名作为项目名 e.g., models/yolov8n.pt -> yolov8n
        model_filename = Path(self.model_name).stem
        name_dir = f"train_{model_filename}"

        results = self.model.train(
            data=data_yaml,
            project=project_dir,
            name=name_dir,
            exist_ok=True,
            **config_dict  # 此时 config_dict 已经干净了
        )
        print(f"[Success] 训练完成。结果保存在: {project_dir}/{name_dir}")
        return results

    def predict(self, source, conf=0.25, save=True):
        """执行推理"""
        if not self.model:
            raise ValueError("模型未初始化")

        print(f"[System] 开始推理: {source}")

        project_dir = 'runs/detect'
        name_dir = 'predict'

        results = self.model.predict(
            source=source,
            conf=conf,
            save=save,
            project=project_dir,
            name=name_dir,
            exist_ok=True
        )
        return results