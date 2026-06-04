"""
Stage 1: U2-Net 骨骼分割 → 提取初始关键点

从原始 predict.py 移植的核心推理逻辑，参数化所有路径。
"""
import os
import sys
import json
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms
from scipy.ndimage import label
import config


# ================================================================
# 后处理函数 (从原始 predict.py 移植)
# ================================================================

def retain_largest_components(mask, num_components):
    """保留最大的 num_components 个连通组件"""
    mask_np = mask.copy().astype(np.uint8)
    labels_im, num_labels = label(mask_np)

    # 统计每个label的像素数
    pixel_num = {}
    for lbl in range(1, num_labels + 1):
        pixel_num[lbl] = int(np.sum(labels_im == lbl))
    pixel_num = sorted(pixel_num.items(), key=lambda x: x[1], reverse=True)

    # 将不属于前 num_components 的label置零
    for idx, (pixel_value, _) in enumerate(pixel_num):
        if idx >= num_components:
            mask[labels_im == pixel_value] = 0

    return mask


def swap(mask):
    """
    处理类别交换问题：
    - 将 label=1 中非最大连通组件的像素转为 label=2
    - 将 label=2 中非最大连通组件的像素转为 label=2
    - 最后交换 label=1 和 label=2 的区域
    """
    if len(np.unique(mask)) < 3:
        return mask

    # 处理 label 1
    tmp1 = (mask == 1).astype(np.uint8)
    labels_im, num_labels = label(tmp1)
    if num_labels >= 1:
        pixel_num = {}
        for lbl in range(1, num_labels + 1):
            pixel_num[lbl] = int(np.sum(labels_im == lbl))
        pixel_num = sorted(pixel_num.items(), key=lambda x: x[1], reverse=True)
        max_pixel_value = pixel_num[0][0]
        tmp1[(labels_im != max_pixel_value) & (labels_im != 0)] = 2

    # 处理 label 2
    tmp2 = (mask == 2).astype(np.uint8)
    labels_im, num_labels = label(tmp2)
    if num_labels >= 1:
        pixel_num = {}
        for lbl in range(1, num_labels + 1):
            pixel_num[lbl] = int(np.sum(labels_im == lbl))
        pixel_num = sorted(pixel_num.items(), key=lambda x: x[1], reverse=True)
        max_pixel_value = pixel_num[0][0]
        tmp2[(labels_im != max_pixel_value) & (labels_im != 0)] = 2

    # 交换
    mask[tmp1 == 1] = 1
    mask[tmp1 == 2] = 2
    mask[tmp2 == 1] = 2
    mask[tmp2 == 2] = 1

    return mask


def check_mask(mask):
    """每个类别只保留最大的连通组件"""
    result = np.zeros_like(mask, dtype=np.uint8)
    for i in [1, 2]:
        region = retain_largest_components((mask == i).astype(np.uint8), 1)
        result[region == 1] = i
    return result


def postprocess_image(mask):
    """完整的后处理流水线"""
    img_bin = (mask != 0).astype(np.uint8)

    # 开运算 (去噪) + 闭运算 (填孔)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    img_bin = cv2.morphologyEx(img_bin, cv2.MORPH_OPEN, kernel)
    img_bin = cv2.morphologyEx(img_bin, cv2.MORPH_CLOSE, kernel)

    # 保留最大2个连通组件
    img_bin = retain_largest_components(img_bin, 2)
    mask = img_bin * mask

    # swap 和 check
    mask = swap(swap(mask))
    mask = check_mask(mask)

    return mask


# ================================================================
# 最远点计算
# ================================================================

def compute_farthest_points(mask_binary):
    """
    从二值mask中找出轮廓的最远两点

    Args:
        mask_binary: (H, W) uint8, 0/1 或 0/255

    Returns:
        [x1, y1, x2, y2] 列表，保证 x1 <= x2 (左→右)
    """
    if mask_binary.max() == 0:
        return [0.0, 0.0, 0.0, 0.0]

    mask_uint8 = mask_binary.astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return [0.0, 0.0, 0.0, 0.0]

    max_contour = max(contours, key=cv2.contourArea)
    coords = max_contour[:, 0]  # (N, 2)

    if len(coords) < 2:
        return [0.0, 0.0, 0.0, 0.0]

    # 暴力找最远两点 (论文中骨骼轮廓点数不多，可以接受)
    max_dist = 0
    point_a, point_b = coords[0], coords[1]
    for j in range(len(coords)):
        for k in range(j + 1, len(coords)):
            dist = np.linalg.norm(coords[j].astype(float) - coords[k].astype(float))
            if dist > max_dist:
                max_dist = dist
                point_a = coords[j]
                point_b = coords[k]

    x1, y1 = float(point_a[0]), float(point_a[1])
    x2, y2 = float(point_b[0]), float(point_b[1])

    # PS排序: 保证 p1.x <= p2.x
    if x1 > x2:
        x1, y1, x2, y2 = x2, y2, x1, y1

    return [x1, y1, x2, y2]


# ================================================================
# 单张图像处理
# ================================================================

def process_single_image(img_path, model, device, output_dir=None):
    """
    处理单张图像：推理 → 后处理 → 提取最远点

    Args:
        img_path: 图像路径
        model: U2-Net 模型
        device: torch device
        output_dir: 保存可视化结果的目录 (可选)

    Returns:
        dict: {"filename": str, "keypoints": [x1,y1,x2,y2]} 或 None
    """
    filename = os.path.basename(img_path)

    # ---- 加载图像 ----
    original_img = Image.open(img_path).convert('RGB')
    orig_w, orig_h = original_img.size

    # ---- 预处理 ----
    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(config.UNET_INPUT_SIZE),
        transforms.Normalize(mean=config.UNET_MEAN, std=config.UNET_STD),
    ])
    img_tensor = data_transform(original_img).unsqueeze(0).to(device)

    # ---- 推理 ----
    with torch.no_grad():
        output = model(img_tensor)
        pred = output['out'].argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)

    # ---- 后处理 ----
    pred_processed = postprocess_image(pred)

    # ---- 构建彩色mask并缩放回原始尺寸 ----
    # 简单二值化: 非零归为1
    mask_binary = (pred_processed > 0).astype(np.uint8)

    # 缩放回原始尺寸
    mask_resized = cv2.resize(mask_binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    # ---- 计算最远点 ----
    keypoints = compute_farthest_points(mask_resized)

    # ---- 保存可视化 ----
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # 彩色叠加
        original_np = np.array(original_img)
        colored = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
        colored[mask_resized > 0] = [255, 0, 0]

        combined = cv2.addWeighted(original_np, 0.8, colored, 0.2, 0)

        # 画关键点
        kp = keypoints
        if kp[0] != 0 or kp[1] != 0:
            cv2.circle(combined, (int(kp[0]), int(kp[1])), 5, (0, 255, 255), -1)
            cv2.circle(combined, (int(kp[2]), int(kp[3])), 5, (0, 255, 255), -1)
            cv2.line(combined, (int(kp[0]), int(kp[1])), (int(kp[2]), int(kp[3])),
                     (0, 255, 255), 2, cv2.LINE_AA)

        save_path = os.path.join(output_dir, filename)
        combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        config.imwrite(save_path, combined_bgr)

        # 同时保存二值mask到 masks 子目录 (用于计算Dice/mIoU)
        mask_binary_dir = os.path.join(output_dir, "..", "stage1_binary_masks")
        os.makedirs(mask_binary_dir, exist_ok=True)
        mask_save = (mask_resized * 255).astype(np.uint8)
        config.imwrite(os.path.join(mask_binary_dir, filename), mask_save)

    return {"filename": filename, "keypoints": keypoints}


# ================================================================
# 批量处理
# ================================================================

def run_stage1(image_dir, output_mask_dir, output_json_path, model, device):
    """
    对指定目录中的所有图像运行 Stage 1 (U-Net 分割 + 关键点提取)

    Args:
        image_dir: 输入图像目录
        output_mask_dir: 可视化输出目录
        output_json_path: 关键点 JSON 输出路径
        model: U2-Net 模型
        device: torch device

    Returns:
        list: 关键点结果列表 [{"filename": ..., "keypoints": [...]}, ...]
    """
    print(f"\n{'='*60}")
    print(f"[Stage 1] 开始 U-Net 分割推理...")
    print(f"[Stage 1] 图像目录: {image_dir}")
    print(f"[Stage 1] 输出目录: {output_mask_dir}")
    print(f"{'='*60}")

    image_files = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    print(f"[Stage 1] 找到 {len(image_files)} 张图像")

    results = []
    for i, img_file in enumerate(image_files):
        img_path = os.path.join(image_dir, img_file)
        try:
            result = process_single_image(img_path, model, device,
                                          output_dir=output_mask_dir)
            results.append(result)
            if (i + 1) % 20 == 0 or (i + 1) == len(image_files):
                print(f"[Stage 1] 进度: {i+1}/{len(image_files)}")
        except Exception as e:
            print(f"[Stage 1] 警告: 处理 {img_file} 时出错: {e}")
            results.append({"filename": img_file, "keypoints": [0, 0, 0, 0]})

    # 保存 JSON
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[Stage 1] 关键点已保存至: {output_json_path}")
    print(f"[Stage 1] 完成! 共处理 {len(results)} 张图像")

    return results


# ================================================================
# 测试入口
# ================================================================

if __name__ == "__main__":
    from model_loader import load_unet_model

    device = torch.device(config.DEVICE)
    print(f"设备: {device}")

    unet = load_unet_model(config.WEIGHTS_UNET, config.UNET_NUM_CLASSES, device)

    # 测试单张图像
    test_img = os.path.join(config.TEST_IMAGE_DIR, "10201.png")
    if os.path.exists(test_img):
        result = process_single_image(test_img, unet, device,
                                       output_dir=r"d:\深度学习\output\stage1_masks")
        print(f"测试结果: {result}")
    else:
        # 找第一张可用图像
        imgs = [f for f in os.listdir(config.TEST_IMAGE_DIR) if f.endswith('.png')]
        if imgs:
            test_img = os.path.join(config.TEST_IMAGE_DIR, imgs[0])
            result = process_single_image(test_img, unet, device,
                                           output_dir=r"d:\深度学习\output\stage1_masks")
            print(f"测试结果: {result}")
