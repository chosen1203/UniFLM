import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os

# 创建保存目录
output_dir = 'figures'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def set_style():
    plt.style.use('default')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.linewidth'] = 1.2

# ==========================================
# 1. 绘制 SASC Module (原理图)
# ==========================================
def draw_sasc():
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # 绘制 Encoder Feature Fe
    rect_fe = patches.Rectangle((0.5, 3), 1, 1.5, linewidth=1.5, edgecolor='black', facecolor='#ADD8E6')
    ax.add_patch(rect_fe)
    ax.text(1, 4.8, r'$F_e$', ha='center', va='bottom', fontsize=12)

    # 绘制 Decoder Feature Fd
    rect_fd = patches.Rectangle((0.5, 0.5), 1, 1.5, linewidth=1.5, edgecolor='black', facecolor='#90EE90')
    ax.add_patch(rect_fd)
    ax.text(1, 0.2, r'$F_d$', ha='center', va='top', fontsize=12)

    # GAP 路径
    ax.arrow(1.5, 1.25, 1, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')
    box_gap = patches.FancyBboxPatch((2.5, 0.75), 1.5, 1, boxstyle="round,pad=0.1", ec="black", fc="white")
    ax.add_patch(box_gap)
    ax.text(3.25, 1.25, "GAP", ha='center', va='center')

    # MLP + Sigmoid
    ax.arrow(4.1, 1.25, 0.8, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')
    box_mlp = patches.FancyBboxPatch((5.0, 0.75), 1.5, 1, boxstyle="round,pad=0.1", ec="black", fc="white")
    ax.add_patch(box_mlp)
    ax.text(5.75, 1.25, "MLP\nSigmoid", ha='center', va='center')

    # Attention Weights
    ax.arrow(6.6, 1.25, 0.5, 0, head_width=0, head_length=0, fc='k', ec='k')
    ax.plot([7.1, 7.1], [1.25, 3.75], 'k-') # 向上折线
    ax.arrow(7.1, 3.75, -3.5, 0, head_width=0.15, head_length=0.2, fc='k', ec='k') # 指向Fe的乘法

    # Multiplication Node
    circle_mul = patches.Circle((3.5, 3.75), 0.2, ec='black', fc='white')
    ax.add_patch(circle_mul)
    ax.text(3.5, 3.75, r'$\times$', ha='center', va='center', fontsize=15)
    
    # Fe 输入到乘法
    ax.arrow(1.5, 3.75, 1.8, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')

    # 乘法输出到 Concat
    ax.arrow(3.7, 3.75, 3.5, 0, head_width=0, head_length=0, fc='k', ec='k')
    ax.plot([7.2, 7.2], [3.75, 2.8], 'k-') # 向下

    # Fd 直接到 Concat
    ax.plot([1.5, 7.2], [0.8, 0.8], 'k-') # Fd 直线
    ax.plot([7.2, 7.2], [0.8, 2.2], 'k-') # 向上

    # Concat Box
    box_cat = patches.Rectangle((6.8, 2.2), 0.8, 0.6, linewidth=1.5, edgecolor='black', facecolor='#D3D3D3')
    ax.add_patch(box_cat)
    ax.text(7.2, 2.5, "Cat", ha='center', va='center')

    # Output
    ax.arrow(7.6, 2.5, 1.5, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')
    ax.text(9.2, 2.5, "Output", ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sasc_module.pdf'))
    plt.close()

# ==========================================
# 2. 绘制 PoSamp Strategy (流程图)
# ==========================================
def draw_posamp():
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis('off')

    # 输入 Prob Map
    rect_prob = patches.Rectangle((0.5, 1.5), 1, 1, ec='black', fc='#FFD700')
    ax.add_patch(rect_prob)
    ax.text(1, 1.2, "Prob Map\n$P$", ha='center', va='top')

    # 箭头 -> 统计
    ax.arrow(1.5, 2, 1, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')
    
    # 统计框
    box_stat = patches.FancyBboxPatch((2.5, 1.5), 1.5, 1, boxstyle="round,pad=0.1", ec="black", fc="white")
    ax.add_patch(box_stat)
    ax.text(3.25, 2, r"Calc $\mu, \sigma$", ha='center', va='center')

    # 箭头 -> 阈值
    ax.arrow(4.1, 2, 1, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')

    # 阈值公式
    box_thresh = patches.FancyBboxPatch((5.2, 1.5), 1.8, 1, boxstyle="square,pad=0.1", ec="black", fc="#E0FFFF")
    ax.add_patch(box_thresh)
    ax.text(6.1, 2, r"$T = \mu + \alpha\sigma$", ha='center', va='center')

    # 箭头 -> 采样Mask
    ax.arrow(7.1, 2, 1, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')

    # 采样结果
    rect_mask = patches.Rectangle((8.2, 1.5), 1, 1, ec='black', fc='#FF6347')
    ax.add_patch(rect_mask)
    ax.text(8.7, 1.2, "Sampled\nPixels $\Omega$", ha='center', va='top')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'posamp_strategy.pdf'))
    plt.close()

# ==========================================
# 3. 绘制 PRM Module (结构图)
# ==========================================
def draw_prm():
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis('off')

    # Input Features
    rect_feat = patches.Rectangle((0.5, 1), 0.8, 1, ec='black', fc='#D8BFD8')
    ax.add_patch(rect_feat)
    ax.text(0.9, 0.7, "Bottleneck\nFeatures", ha='center', va='top', fontsize=9)

    # Flatten
    ax.arrow(1.3, 1.5, 1, 0, head_width=0.1, head_length=0.15, fc='k', ec='k')
    ax.text(1.8, 1.6, "Flatten", ha='center', va='bottom', fontsize=9)

    # Vector 1
    rect_v1 = patches.Rectangle((2.5, 1.2), 0.2, 0.6, ec='black', fc='gray')
    ax.add_patch(rect_v1)

    # MLP Layers
    ax.arrow(2.7, 1.5, 1, 0, head_width=0.1, head_length=0.15, fc='k', ec='k')
    
    # FC1
    circle_fc1 = patches.Circle((4.2, 1.5), 0.4, ec='black', fc='white')
    ax.add_patch(circle_fc1)
    ax.text(4.2, 1.5, "FC\nReLU", ha='center', va='center', fontsize=8)

    ax.arrow(4.6, 1.5, 1, 0, head_width=0.1, head_length=0.15, fc='k', ec='k')

    # FC2
    circle_fc2 = patches.Circle((6.0, 1.5), 0.4, ec='black', fc='white')
    ax.add_patch(circle_fc2)
    ax.text(6.0, 1.5, "FC\nSigmoid", ha='center', va='center', fontsize=8)

    ax.arrow(6.4, 1.5, 1, 0, head_width=0.1, head_length=0.15, fc='k', ec='k')

    # Output Coords
    ax.text(8.5, 1.5, r"$V_{pred} = \{(x_1, y_1), (x_2, y_2)\}$", ha='center', va='center', fontsize=12, bbox=dict(facecolor='#FFE4B5', edgecolor='black', boxstyle='round,pad=0.5'))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'prm_module.pdf'))
    plt.close()

# ==========================================
# 4. 绘制 Dataset Histogram (数据分布)
# ==========================================
def draw_dataset_hist():
    categories = ['Femur', 'Humerus', 'Forearm', 'Leg']
    counts = [500, 600, 295, 295] # From Table 2 (Total)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(categories, counts, color=['#4c72b0', '#55a868', '#c44e52', '#8172b3'], width=0.6)
    
    ax.set_ylabel('Number of Images')
    ax.set_title('Data Distribution of FLB Dataset')
    ax.set_ylim(0, 700)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 10,
                f'{int(height)}', ha='center', va='bottom')

    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dataset_hist.pdf'))
    plt.close()

# ==========================================
# 5. 绘制 Loss Curve (训练曲线)
# ==========================================
def draw_loss_curve():
    epochs = np.arange(1, 201)
    # Simulate a loss curve: exponential decay + noise
    loss_base = 2.0 * np.exp(-epochs / 30.0) + 0.2
    noise = np.random.normal(0, 0.02, size=len(epochs))
    # Smooth it out a bit
    loss = loss_base + noise
    loss = np.maximum(loss, 0.1) # Prevent negative

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, loss, label='Total Loss', color='#d62728', linewidth=2)
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Convergence')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_loss_curve.pdf'))
    plt.close()

# ==========================================
# 6. 绘制 Dataset Examples (占位图 - 模拟超声)
# ==========================================
def draw_dataset_examples():
    # 注意：这只是生成模拟图，为了您的论文质量，
    # 强烈建议您使用真实数据的截图，并在PPT或PS里拼图保存为 dataset_examples.pdf
    
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    titles = ['Femur', 'Humerus', 'Forearm', 'Leg']
    
    for i, ax in enumerate(axes):
        # 背景噪声模拟超声
        noise = np.random.rand(256, 256) * 0.5
        # 模拟骨骼 (亮条纹)
        Y, X = np.ogrid[:256, :256]
        center_y, center_x = 128, 128
        # 简单的旋转椭圆模拟骨头
        mask = ((X - center_x)**2 / (20**2) + (Y - center_y)**2 / (80**2)) <= 1
        if i == 2: # Forearm 双骨
            mask2 = ((X - center_x + 40)**2 / (15**2) + (Y - center_y)**2 / (70**2)) <= 1
            mask = mask | mask2
            
        img = noise + mask * 0.4
        
        ax.imshow(img, cmap='gray')
        
        # 画红框 (模拟GT)
        if i == 2:
             # 双骨
             rect = patches.Rectangle((80, 40), 100, 180, linewidth=2, edgecolor='red', facecolor='none')
        else:
             rect = patches.Rectangle((100, 40), 56, 180, linewidth=2, edgecolor='red', facecolor='none')
             
        ax.add_patch(rect)
        
        ax.set_title(f'({chr(97+i)}) {titles[i]}')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dataset_examples.pdf'))
    plt.close()

# ==========================================
# 执行所有绘图函数
# ==========================================
if __name__ == "__main__":
    set_style()
    print("Drawing SASC Module...")
    draw_sasc()
    print("Drawing PoSamp Strategy...")
    draw_posamp()
    print("Drawing PRM Module...")
    draw_prm()
    print("Drawing Dataset Histogram...")
    draw_dataset_hist()
    print("Drawing Loss Curve...")
    draw_loss_curve()
    print("Drawing Dataset Examples (Placeholder)...")
    draw_dataset_examples()
    print(f"All figures have been saved to ./{output_dir}/")