import matplotlib.pyplot as plt
import numpy as np
import os

# 确保保存目录存在
output_dir = 'figures'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def draw_lambda_sensitivity():
    # 1. 准备数据 (对应您论文表格中的数据)
    lambdas = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    
    # 分割指标 (Dice %): 数值越高越好
    dice_scores = np.array([86.24, 86.88, 87.15, 87.50, 87.95, 88.13, 87.80, 87.45, 87.10, 86.55, 86.10])
    
    # 测量指标 (MAE mm): 数值越低越好
    mae_errors = np.array([1.85, 1.79, 1.72, 1.68, 1.55, 1.48, 1.52, 1.58, 1.65, 1.75, 1.82])

    # 2. 创建画布
    fig, ax1 = plt.subplots(figsize=(8, 5))

    # 3. 设置全局样式
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 12
    
    # -----------------------------
    # 绘制左侧 Y 轴 (Dice)
    # -----------------------------
    color_dice = '#d62728'  # 红色系
    ax1.set_xlabel(r'Hyperparameter $\lambda$ Value', fontsize=12)
    ax1.set_ylabel('Segmentation Dice (%)', color=color_dice, fontsize=12)
    
    # 画线 + 标记点
    line1, = ax1.plot(lambdas, dice_scores, color=color_dice, marker='o', linewidth=2, markersize=6, label='Dice Score')
    ax1.tick_params(axis='y', labelcolor=color_dice)
    
    # 设置左轴范围，让曲线居中好看一点
    ax1.set_ylim(85.5, 88.5) 

    # -----------------------------
    # 绘制右侧 Y 轴 (MAE)
    # -----------------------------
    ax2 = ax1.twinx()  # 实例化共享X轴的第二个坐标轴
    color_mae = '#1f77b4'  # 蓝色系
    ax2.set_ylabel('Measurement MAE (mm)', color=color_mae, fontsize=12)
    
    # 画线 + 标记点 (注意：MAE越低越好，所以这里不仅画线，还可以把Y轴反转，或者就这样展示)
    # 这里我们正常展示，体现出“Dice升高时MAE降低”的反相关最佳点
    line2, = ax2.plot(lambdas, mae_errors, color=color_mae, marker='s', linestyle='--', linewidth=2, markersize=6, label='MAE Error')
    ax2.tick_params(axis='y', labelcolor=color_mae)
    
    # 设置右轴范围
    ax2.set_ylim(1.4, 1.9)

    # -----------------------------
    # 标注最佳点 (lambda = 1.0)
    # -----------------------------
    # 在 lambda=1.0 处画一条垂直虚线
    plt.axvline(x=1.0, color='gray', linestyle=':', alpha=0.8)
    
    # 添加文本注释
    ax1.text(1.0, 88.2, 'Optimal $\lambda=1.0$', ha='center', va='bottom', color='black', fontsize=10, fontweight='bold')

    # -----------------------------
    # 图例与网格
    # -----------------------------
    # 合并两个轴的图例
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', frameon=True)

    ax1.grid(True, linestyle='--', alpha=0.3)
    plt.title(r'Sensitivity Analysis of $\lambda$ on Model Performance')

    # 4. 保存
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'lambda_sensitivity.pdf')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Figure saved to {save_path}")

if __name__ == "__main__":
    draw_lambda_sensitivity()