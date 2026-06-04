"""
指标计算模块 - 实现论文所有评估指标

指标列表:
  - 分割: Dice系数, mIoU (与GT mask对比)
  - 关键点: MAE, MSE, RMSE, R², DPEDE (与COCO GT对比)
  - 对比: 初始关键点 vs 精修关键点 vs GT

修复了原 cal_MSE.py 的索引bug (使用 [2,3] 而非 [3,4])
"""
import os
import json
import numpy as np
import cv2
from pycocotools.coco import COCO
import config


# ================================================================
# 分割指标
# ================================================================

def compute_seg_metrics(pred_mask_dir, gt_mask_dir, verbose=True):
    """
    计算分割指标: Dice系数 和 mIoU

    Args:
        pred_mask_dir: 预测的二值mask目录
        gt_mask_dir: GT mask目录

    Returns:
        dict: {"dice_mean": float, "dice_std": float, "miou_mean": float, "miou_std": float, "count": int}
    """
    if verbose:
        print(f"\n[指标] 计算分割指标...")
        print(f"[指标] 预测mask: {pred_mask_dir}")
        print(f"[指标] GT mask: {gt_mask_dir}")

    pred_files = set(f for f in os.listdir(pred_mask_dir) if f.endswith('.png'))
    gt_files = set(f for f in os.listdir(gt_mask_dir) if f.endswith('.png'))

    common_files = sorted(pred_files & gt_files)
    if verbose:
        print(f"[指标] 预测mask: {len(pred_files)} 张, GT mask: {len(gt_files)} 张, 匹配: {len(common_files)} 张")

    if len(common_files) == 0:
        print("[指标] 警告: 没有匹配的mask, 跳过分割指标")
        return {"dice_mean": 0, "dice_std": 0, "miou_mean": 0, "miou_std": 0, "count": 0}

    dice_list = []
    iou_list = []

    for fname in common_files:
        pred_path = os.path.join(pred_mask_dir, fname)
        gt_path = os.path.join(gt_mask_dir, fname)

        pred = config.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        gt = config.imread(gt_path, cv2.IMREAD_GRAYSCALE)

        if pred is None or gt is None:
            continue

        # 二值化 - 使用 >0 而不是固定阈值，兼容 0/1 和 0/255 两种 mask 格式
        pred_bin = (pred > 0).astype(np.uint8)
        gt_bin = (gt > 0).astype(np.uint8)

        intersection = np.sum(pred_bin & gt_bin)
        pred_sum = np.sum(pred_bin)
        gt_sum = np.sum(gt_bin)

        # Dice
        if pred_sum + gt_sum == 0:
            dice = 1.0  # 两者均为空 → 完美
        else:
            dice = 2.0 * intersection / (pred_sum + gt_sum)
        dice_list.append(dice)

        # IoU
        union = np.sum(pred_bin | gt_bin)
        if union == 0:
            iou = 1.0  # 两者均为空 → 完美
        else:
            iou = intersection / union
        iou_list.append(iou)

    dice_mean = float(np.mean(dice_list)) if dice_list else 0.0
    dice_std = float(np.std(dice_list)) if dice_list else 0.0
    miou_mean = float(np.mean(iou_list)) if iou_list else 0.0
    miou_std = float(np.std(iou_list)) if iou_list else 0.0

    result = {
        "dice_mean": round(dice_mean, 4),
        "dice_std": round(dice_std, 4),
        "miou_mean": round(miou_mean, 4),
        "miou_std": round(miou_std, 4),
        "count": len(dice_list),
    }
    if verbose:
        print(f"[指标] Dice: {dice_mean:.4f} ± {dice_std:.4f}, mIoU: {miou_mean:.4f} ± {miou_std:.4f} (n={len(dice_list)})")

    return result


# ================================================================
# 关键点指标
# ================================================================

def ensure_leftmost(points_array):
    """保证点对左→右排序"""
    if points_array[0] > points_array[2]:
        return np.array([points_array[2], points_array[3], points_array[0], points_array[1]])
    return points_array


def load_coco_gt(coco_path, verbose=True):
    """
    从COCO JSON加载GT关键点

    Returns:
        dict: {filename: [x1, y1, x2, y2]}
    """
    coco = COCO(coco_path)
    gt_map = {}

    for img_id in coco.imgs:
        img_info = coco.imgs[img_id]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        for ann in anns:
            if "keypoints" not in ann or max(ann["keypoints"]) == 0:
                continue

            # COCO格式: [x1, y1, v1, x2, y2, v2]
            kpts = np.array(ann["keypoints"]).reshape(-1, 3)
            # 取前两个点的 x,y (忽略可见性标记)
            kp_list = [float(kpts[0, 0]), float(kpts[0, 1]), float(kpts[1, 0]), float(kpts[1, 1])]

            # PS排序
            kp_list = ensure_leftmost(np.array(kp_list)).tolist()

            gt_map[img_info["file_name"]] = kp_list

    if verbose:
        print(f"[指标] 从COCO加载了 {len(gt_map)} 个GT关键点")
    return gt_map


def compute_kpt_metrics(pred_json, gt_map_or_coco, verbose=True):
    """
    计算关键点指标: MAE, MSE, RMSE, R², DPEDE

    Args:
        pred_json: 预测关键点JSON路径 或 list
        gt_map_or_coco: GT映射 {filename: [x1,y1,x2,y2]} 或 COCO JSON路径

    Returns:
        dict: 指标字典
    """
    # 加载预测
    if isinstance(pred_json, str):
        with open(pred_json, 'r') as f:
            pred_data = json.load(f)
    else:
        pred_data = pred_json

    # 加载GT
    if isinstance(gt_map_or_coco, str):
        gt_map = load_coco_gt(gt_map_or_coco)
    else:
        gt_map = gt_map_or_coco

    # 构建预测映射
    pred_map = {}
    for item in pred_data:
        pred_map[item["filename"]] = item["keypoints"]

    # 取交集
    common_files = sorted(set(pred_map.keys()) & set(gt_map.keys()))
    if verbose:
        print(f"[指标] 预测关键点: {len(pred_map)}, GT关键点: {len(gt_map)}, 匹配: {len(common_files)}")

    if len(common_files) == 0:
        print("[指标] 警告: 没有匹配的关键点!")
        return {"mae": 0, "mse": 0, "rmse": 0, "r2": 0, "dpede": 0, "count": 0}

    # 收集所有坐标误差
    all_pred_vals = []
    all_gt_vals = []
    dpede_list = []

    for fname in common_files:
        pred_kpts = ensure_leftmost(np.array(pred_map[fname], dtype=np.float64))
        gt_kpts = ensure_leftmost(np.array(gt_map[fname], dtype=np.float64))

        # 坐标维度误差
        all_pred_vals.extend(pred_kpts.tolist())
        all_gt_vals.extend(gt_kpts.tolist())

        # DPEDE: 起始点偏差 + 终点偏差
        start_dev = np.linalg.norm(pred_kpts[:2] - gt_kpts[:2])
        end_dev = np.linalg.norm(pred_kpts[2:] - gt_kpts[2:])
        dpede_list.append(start_dev + end_dev)

    pred_arr = np.array(all_pred_vals)
    gt_arr = np.array(all_gt_vals)

    # MAE
    mae = float(np.mean(np.abs(pred_arr - gt_arr)))

    # MSE
    mse = float(np.mean((pred_arr - gt_arr) ** 2))

    # RMSE
    rmse = float(np.sqrt(mse))

    # R²
    ss_total = np.sum((gt_arr - np.mean(gt_arr)) ** 2)
    ss_residual = np.sum((gt_arr - pred_arr) ** 2)
    r2 = float(1.0 - (ss_residual / ss_total)) if ss_total > 0 else 0.0

    # DPEDE (像素单位)
    dpede_mean = float(np.mean(dpede_list))
    dpede_std = float(np.std(dpede_list))

    result = {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "dpede_mean": round(dpede_mean, 4),
        "dpede_std": round(dpede_std, 4),
        "count": len(common_files),
    }

    if verbose:
        print(f"[指标] MAE={mae:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")
        print(f"[指标] DPEDE={dpede_mean:.4f} ± {dpede_std:.4f} (像素)")

    return result


def compute_all_metrics(stage1_json, stage2_json, coco_path,
                        pred_mask_dir=None, gt_mask_dir=None):
    report = {}
    gt_map = load_coco_gt(coco_path, verbose=False)

    if pred_mask_dir and gt_mask_dir and os.path.exists(pred_mask_dir):
        report["segmentation"] = compute_seg_metrics(pred_mask_dir, gt_mask_dir, verbose=False)
    else:
        report["segmentation"] = {"note": "no mask dir, skip"}

    report["initial_keypoints"] = compute_kpt_metrics(stage1_json, gt_map, verbose=False)
    report["final_keypoints"] = compute_kpt_metrics(stage2_json, gt_map, verbose=False)

    if report["initial_keypoints"]["count"] > 0 and report["final_keypoints"]["count"] > 0:
        init_mae = report["initial_keypoints"]["mae"]
        final_mae = report["final_keypoints"]["mae"]
        improvement = (init_mae - final_mae) / init_mae * 100 if init_mae > 0 else 0
        report["improvement"] = {"mae_improvement_pct": round(improvement, 2)}

    return report


# ================================================================
# 测试
# ================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, r"d:\深度学习\pipeline")
    import config

    # 测试GT加载
    gt_map = load_coco_gt(config.COCO_ANNO_PATH)
    print(f"GT样本: {list(gt_map.items())[:2]}")
