"""
UniFLM 论文推理 - 主编排脚本
"""
import os
import sys
import json
import time
import torch

# ---- 强制 UTF-8 编码 (解决 Windows GBK 终端问题) ----
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# 确保 pipeline 目录在路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from model_loader import load_unet_model, load_point_model
from stage1_seg import run_stage1
from stage2_kpt import run_stage2
from metrics import compute_all_metrics


def main():
    print("=" * 70)
    print("  UniFLM 论文推理流水线")
    print("  United Segmentation and Measurement on Fetal Limb")
    print("=" * 70)

    # ---- 创建输出目录 ----
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.STAGE1_MASK_DIR, exist_ok=True)
    os.makedirs(config.STAGE2_VIZ_DIR, exist_ok=True)

    # ---- 设备 ----
    device = torch.device(config.DEVICE)
    print(f"\n设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # ================================================================
    # 步骤 1: 加载模型
    # ================================================================
    total_start = time.time()

    print("\n" + "=" * 60)
    print("步骤 1/4: 加载模型")
    print("=" * 60)

    # 加载 U2-Net
    unet = load_unet_model(
        config.WEIGHTS_UNET,
        config.UNET_NUM_CLASSES,
        device
    )

    # 加载 ResNet50
    point_model = load_point_model(
        config.WEIGHTS_POINT,
        config.POINT_NUM_CLASSES,
        device
    )

    # ================================================================
    # 步骤 2: Stage 1 - U-Net 分割
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 2/4: Stage 1 - U-Net 骨骼分割")
    print("=" * 60)

    t1 = time.time()
    run_stage1(
        image_dir=config.TEST_IMAGE_DIR,
        output_mask_dir=config.STAGE1_MASK_DIR,
        output_json_path=config.STAGE1_JSON,
        model=unet,
        device=device,
    )
    stage1_time = time.time() - t1
    print(f"\nStage 1 耗时: {stage1_time:.1f}s")

    # 释放 U-Net 显存 (如果显存紧张)
    if device.type == "cuda":
        del unet
        torch.cuda.empty_cache()
        print("已释放 U-Net 显存")

    # ================================================================
    # 步骤 3: Stage 2 - 关键点精修
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 3/4: Stage 2 - ResNet50 关键点精修")
    print("=" * 60)

    t2 = time.time()
    run_stage2(
        image_dir=config.TEST_IMAGE_DIR,
        initial_points_json=config.STAGE1_JSON,
        model=point_model,
        device=device,
        output_json=config.STAGE2_JSON,
        output_viz_dir=config.STAGE2_VIZ_DIR,
    )
    stage2_time = time.time() - t2
    print(f"\nStage 2 耗时: {stage2_time:.1f}s")

    # 释放 Point Model 显存
    if device.type == "cuda":
        del point_model
        torch.cuda.empty_cache()

    # ================================================================
    # 步骤 4: 计算指标
    # ================================================================
    print("\n" + "=" * 60)
    print("步骤 4/4: 计算论文指标")
    print("=" * 60)

    # 二值mask目录
    binary_mask_dir = os.path.join(config.OUTPUT_DIR, "stage1_binary_masks")

    report = compute_all_metrics(
        stage1_json=config.STAGE1_JSON,
        stage2_json=config.STAGE2_JSON,
        coco_path=config.COCO_ANNO_PATH,
        pred_mask_dir=binary_mask_dir,
        gt_mask_dir=config.GT_MASK_DIR,
    )

    # ---- 保存报告 ----
    report["metadata"] = {
        "pipeline": "UniFLM",
        "stage1_time_s": round(stage1_time, 1),
        "stage2_time_s": round(stage2_time, 1),
        "total_time_s": round(time.time() - total_start, 1),
        "device": str(device),
        "test_image_dir": config.TEST_IMAGE_DIR,
        "unet_weights": config.WEIGHTS_UNET,
        "point_weights": config.WEIGHTS_POINT,
    }

    with open(config.METRICS_REPORT, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n指标报告已保存至: {config.METRICS_REPORT}")

    # ---- 打印摘要 ----
    print("\n" + "=" * 70)
    print("  论文指标摘要")
    print("=" * 70)

    if "segmentation" in report and report["segmentation"].get("count", 0) > 0:
        seg = report["segmentation"]
        print(f"  Dice 系数:    {seg['dice_mean']:.4f} ± {seg['dice_std']:.4f}")
        print(f"  mIoU:         {seg['miou_mean']:.4f} ± {seg['miou_std']:.4f}")

    print(f"\n  --- 初始关键点 (Stage 1) ---")
    ik = report["initial_keypoints"]
    print(f"  MAE:          {ik['mae']:.4f} (像素)")
    print(f"  RMSE:         {ik['rmse']:.4f} (像素)")
    print(f"  DPEDE:        {ik['dpede_mean']:.4f} ± {ik['dpede_std']:.4f} (像素)")
    print(f"  R2:           {ik['r2']:.4f}")
    print(f"  样本数:       {ik['count']}")

    print(f"\n  --- 最终关键点 (Stage 2) ---")
    fk = report["final_keypoints"]
    print(f"  MAE:          {fk['mae']:.4f} (像素)")
    print(f"  RMSE:         {fk['rmse']:.4f} (像素)")
    print(f"  DPEDE:        {fk['dpede_mean']:.4f} ± {fk['dpede_std']:.4f} (像素)")
    print(f"  R²:           {fk['r2']:.4f}")
    print(f"  样本数:       {fk['count']}")

    if "improvement" in report:
        imp = report["improvement"]
        print(f"\n  --- Stage 2 提升 ---")
        print(f"  MAE 提升:     {imp['mae_improvement_pct']:.1f}%")
        print(f"  DPEDE 提升:   {imp['dpede_improvement_pct']:.1f}%")

    print(f"\n总耗时: {report['metadata']['total_time_s']:.1f}s")
    print("=" * 70)
    print("推理完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
