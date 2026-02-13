import pandas as pd
import numpy as np

# 加载 Excel 文件
file_path = '/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/pre/train_results.xlsx'  # 替换为你的 Excel 文件路径
data = pd.read_excel(file_path)

# 提取 ground truth 点和预测点
gt_points = data['gt_points'].apply(eval).tolist()
predicted_points = data['predicted_points'].apply(eval).tolist()
spacing = data['spacing_1'].tolist()

# 初始化一个列表来存储加权的绝对误差
weighted_absolute_errors = []

# 逐行计算误差并乘以对应的 spacing 值
for gt, pred, sp in zip(gt_points, predicted_points, spacing):
    gt_start, gt_end = np.array(gt[0]), np.array(gt[1])
    pred_start, pred_end = np.array(pred[0]), np.array(pred[1])

    # 计算起始点的偏差
    start_deviation_x = (gt_start[0] - pred_start[0]) * sp
    start_deviation_y = (gt_start[1] - pred_start[1]) * sp
    start_deviation = np.sqrt(start_deviation_x**2 + start_deviation_y**2)

    # 计算终点的偏差
    end_deviation_x = (gt_end[0] - pred_end[0]) * sp
    end_deviation_y = (gt_end[1] - pred_end[1]) * sp
    end_deviation = np.sqrt(end_deviation_x**2 + end_deviation_y**2)

    # 计算DPEDE
    dpede = start_deviation + end_deviation
    weighted_absolute_errors.append(dpede)

# 计算平均绝对误差 (MAE)
mae = np.mean(weighted_absolute_errors)
mae = mae/10

print(f"Mean Absolute Error (MAE): {mae}")