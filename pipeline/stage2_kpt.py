"""
Stage 2: ResNet50 关键点精修

从原始 predict.py 移植的推理逻辑。
输入: 图像 + 初始关键点 (Stage 1 输出)
输出: 精修后的最终关键点
"""
import os
import sys
import json
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms
import config


def cv_imread_safe(file_path):
    """安全读取图像 - 委托给config"""
    return config.imread(file_path)


def cv_imwrite_safe(file_path, img):
    """安全写入图像 - 委托给config"""
    return config.imwrite(file_path, img)


def ensure_leftmost_2(points):
    """
    PS排序: 保证第一个点在左边 (x坐标较小)

    Args:
        points: [x1, y1, x2, y2] 列表

    Returns:
        排序后的 [x1, y1, x2, y2]
    """
    p = list(points)
    if len(p) != 4:
        return p
    if p[0] > p[2]:
        # 交换两个点
        return [p[2], p[3], p[0], p[1]]
    return p


def predict_keypoints(model, image_path, device, initial_points, original_size=None):
    """
    用 ResNet50 预测关键点偏移量，得到最终关键点

    Args:
        model: ResNet50 模型
        image_path: 图像路径
        device: torch device
        initial_points: [x1, y1, x2, y2] 初始关键点 (原始图像坐标)
        original_size: (h, w) 原始图像尺寸, None则自动读取

    Returns:
        numpy array shape (2, 2): [[x1,y1], [x2,y2]] 最终关键点 (原始图像坐标)
    """
    # ---- 加载图像 ----
    image = cv_imread_safe(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if original_size is None:
        h, w = image.shape[:2]
    else:
        h, w = original_size

    # ---- 预处理 (与训练时一致) ----
    # input_size = (256, 192) => (H, W)
    input_h, input_w = config.POINT_INPUT_SIZE

    # 缩放比例
    scale_x = input_w / w
    scale_y = input_h / h

    # 初始点缩放到模型输入尺寸
    np_ini = np.array(initial_points, dtype=np.float32).reshape(2, 2)
    np_ini_scaled = np_ini * [scale_x, scale_y]

    # 图像变换
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(config.POINT_INPUT_SIZE),
        transforms.Normalize(mean=config.POINT_MEAN, std=config.POINT_STD),
    ])
    input_tensor = transform(image_rgb).unsqueeze(0).to(device)

    # ---- 推理 ----
    with torch.no_grad():
        output = model(input_tensor).cpu().numpy().reshape(-1, 2)
        # output 是偏移量 (在模型输入坐标空间)

    # ---- 转换回原始坐标空间 ----
    # 偏移量在模型尺度下 → 原始尺度
    output_original = output * [w / input_w, h / input_h]

    # 最终点 = 初始点 + 偏移量
    predicted_points = output_original + np_ini

    return predicted_points


def draw_keypoints(image_path, predicted_points, save_path):
    """
    在图像上绘制预测的关键点并保存

    Args:
        image_path: 原始图像路径
        predicted_points: (2, 2) 关键点坐标
        save_path: 保存路径
    """
    image = cv_imread_safe(image_path)
    if image is None:
        return

    pts = predicted_points.reshape(2, 2)

    p1 = (int(pts[0][0]), int(pts[0][1]))
    p2 = (int(pts[1][0]), int(pts[1][1]))

    # 黄色圆点
    cv2.circle(image, p1, 5, (0, 255, 255), -1)
    cv2.circle(image, p2, 5, (0, 255, 255), -1)

    # 黄色虚线
    cv2.line(image, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv_imwrite_safe(save_path, image)


def run_stage2(image_dir, initial_points_json, model, device,
               output_json, output_viz_dir):
    """
    对指定目录中的所有图像运行 Stage 2 (关键点精修)

    Args:
        image_dir: 输入图像目录
        initial_points_json: Stage 1 输出的初始关键点 JSON
        model: ResNet50 模型
        device: torch device
        output_json: 精修后关键点 JSON 输出路径
        output_viz_dir: 可视化输出目录

    Returns:
        list: 精修后关键点结果
    """
    print(f"\n{'='*60}")
    print(f"[Stage 2] 开始 ResNet50 关键点精修...")
    print(f"[Stage 2] 图像目录: {image_dir}")
    print(f"[Stage 2] 初始关键点: {initial_points_json}")
    print(f"{'='*60}")

    # 加载初始关键点
    with open(initial_points_json, 'r') as f:
        initial_data = json.load(f)

    # 构建 filename → keypoints 映射
    init_map = {}
    for item in initial_data:
        init_map[item["filename"]] = item["keypoints"]

    results = []
    processed = 0
    skipped = 0

    for filename, initial_kpts in init_map.items():
        img_path = os.path.join(image_dir, filename)
        if not os.path.exists(img_path):
            print(f"[Stage 2] 警告: 找不到图像 {filename}, 跳过")
            skipped += 1
            continue

        try:
            # 读取原始尺寸
            img = cv_imread_safe(img_path)
            h, w = img.shape[:2]

            # PS 排序
            initial_kpts_sorted = ensure_leftmost_2(initial_kpts)

            # 预测
            predicted = predict_keypoints(model, img_path, device,
                                          initial_kpts_sorted, original_size=(h, w))

            # 再次 PS 排序 (预测后可能顺序变化)
            flat_pred = predicted.flatten().tolist()
            flat_pred = ensure_leftmost_2(flat_pred)

            results.append({
                "filename": filename,
                "keypoints": flat_pred
            })

            # 可视化
            if output_viz_dir:
                save_path = os.path.join(output_viz_dir, filename)
                draw_keypoints(img_path, predicted, save_path)

            processed += 1
            if processed % 20 == 0:
                print(f"[Stage 2] 进度: {processed}")

        except Exception as e:
            print(f"[Stage 2] 警告: 处理 {filename} 时出错: {e}")
            results.append({"filename": filename, "keypoints": initial_kpts})
            skipped += 1

    # 保存 JSON
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"[Stage 2] 完成! 处理: {processed}, 跳过: {skipped}")
    print(f"[Stage 2] 精修关键点已保存至: {output_json}")

    return results


# ================================================================
# 测试入口
# ================================================================

if __name__ == "__main__":
    from model_loader import load_point_model

    device = torch.device(config.DEVICE)
    print(f"设备: {device}")

    point_model = load_point_model(config.WEIGHTS_POINT, config.POINT_NUM_CLASSES, device)

    # 测试: 找一张图和初始点
    imgs = sorted([f for f in os.listdir(config.TEST_IMAGE_DIR) if f.endswith('.png')])
    if imgs:
        test_img = os.path.join(config.TEST_IMAGE_DIR, imgs[0])
        # 随机初始点 (在图像中间)
        img = cv2.imread(test_img)
        h, w = img.shape[:2]
        init_pts = [w*0.3, h*0.5, w*0.7, h*0.5]
        pred = predict_keypoints(point_model, test_img, device, init_pts)
        print(f"测试结果 ({imgs[0]}): {pred}")
