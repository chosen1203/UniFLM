"""
UniFLM 推理流水线 - 全局配置文件
所有路径和参数集中管理，单一真相来源
"""

import os
import numpy as np
import cv2


# ============================================================
# 工具函数 - 支持中文路径的图像读写
# ============================================================

def imread(path, flags=cv2.IMREAD_COLOR):
    """安全读取图像, 支持中文路径"""
    img_array = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(img_array, flags)
    return img


def imwrite(path, img):
    """安全写入图像, 支持中文路径"""
    ext = os.path.splitext(path)[1]
    success, img_array = cv2.imencode(ext, img)
    if success:
        img_array.tofile(path)
    return success

# ============================================================
# 项目根路径
# ============================================================
PROJECT_ROOT = r"d:\深度学习"
UNET_SRC_DIR = r"d:\研一论文\model\unet"        # U-Net模型代码所在目录 (用于sys.path)
POINT_MODEL_DIR = r"d:\研一论文\model\point_model"  # Point模型代码所在目录

# ============================================================
# 模型权重路径
# ============================================================
WEIGHTS_UNET = r"d:\研一论文\model\unet\multi_train\best_model_FL.pth"
WEIGHTS_POINT = r"d:\研一论文\model\point_model\weights\point_model.pth"

# ============================================================
# 数据路径
# ============================================================
TEST_IMAGE_DIR = r"d:\深度学习\projectnew\FL\data\data_fl\AnnotationFL_Seg\FL_test300"
GT_MASK_DIR = r"d:\深度学习\projectnew\FL\data\data_fl\AnnotationFL_Seg\test\masks_bones"
COCO_ANNO_PATH = r"d:\深度学习\projectnew\FL\data\data_fl\annotations_points\val_coco.json"

# ============================================================
# 输出路径
# ============================================================
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

STAGE1_MASK_DIR = os.path.join(OUTPUT_DIR, "stage1_masks")
STAGE1_JSON = os.path.join(OUTPUT_DIR, "stage1_keypoints.json")
STAGE2_JSON = os.path.join(OUTPUT_DIR, "stage2_final_keypoints.json")
STAGE2_VIZ_DIR = os.path.join(OUTPUT_DIR, "stage2_visualizations")
METRICS_REPORT = os.path.join(RESULTS_DIR, "metrics_report.json")

# ============================================================
# U-Net (Stage 1) 参数
# ============================================================
UNET_NUM_CLASSES = 2           # 背景 + 骨骼 (out_ch=2)
UNET_INPUT_SIZE = (384, 384)   # 模型输入尺寸 (H, W)
# 超声图像的自定义mean/std (从训练集计算)
UNET_MEAN = (0.709, 0.381, 0.224)
UNET_STD = (0.127, 0.079, 0.043)

# ============================================================
# Point Model / ResNet50 (Stage 2) 参数
# ============================================================
POINT_NUM_CLASSES = 4          # 4个回归值: dx1,dy1,dx2,dy2
POINT_INPUT_SIZE = (256, 192)  # 模型输入尺寸 (H, W) -> 对应代码中的 (256, 192)
# ImageNet标准归一化
POINT_MEAN = (0.485, 0.456, 0.406)
POINT_STD = (0.229, 0.224, 0.225)

# ============================================================
# 推理参数
# ============================================================
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
BATCH_SIZE = 1                 # 推理时逐张处理

print(f"[config] 配置加载完成, 设备: {DEVICE}")
