import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import cv2
import os
import glob
from scipy.spatial import ConvexHull

# ==========================================
# 1. 核心工具函数
# ==========================================

def cv_imread_safe(file_path):
    """解决 Windows 下 OpenCV 无法读取中文路径的问题"""
    try:
        # 使用 numpy 读取文件流，再解码，完美避开路径编码问题
        img_array = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"读取失败: {e}")
        return None

def generate_ultrasound_bg(width=960, height=720):
    """生成模拟超声背景"""
    img = np.zeros((height, width), dtype=np.uint8)
    noise = np.random.normal(0, 30, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)
    mask = np.zeros_like(img)
    center = (width // 2, -150)
    axes = (width - 50, height + 50)
    cv2.ellipse(mask, center, axes, 90, 55, 125, (255), -1)
    img = cv2.bitwise_and(img, mask)
    img = cv2.GaussianBlur(img, (7, 7), 0)
    img = cv2.add(img, 20)
    img = cv2.bitwise_and(img, mask)
    return img

def create_mask_from_points(p1, p2, width=30):
    """生成模拟骨骼Mask"""
    x1, y1 = p1
    x2, y2 = p2
    length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
    angle = np.arctan2(y2-y1, x2-x1) * 180 / np.pi
    cx, cy = (x1+x2)/2, (y1+y2)/2
    center = (int(cx), int(cy))
    axes = (int(length/2) + 15, width) 
    pts = cv2.ellipse2Poly(center, axes, int(angle), 0, 360, 10)
    return pts

def find_endpoints_from_mask(polygon_points):
    """从Mask找端点"""
    hull = ConvexHull(polygon_points)
    hull_points = polygon_points[hull.vertices]
    max_dist = 0
    p1, p2 = hull_points[0], hull_points[1]
    for i in range(len(hull_points)):
        for j in range(i+1, len(hull_points)):
            dist = np.linalg.norm(hull_points[i] - hull_points[j])
            if dist > max_dist:
                max_dist = dist
                p1 = hull_points[i]
                p2 = hull_points[j]
    return p1, p2

# ==========================================
# 2. 准备数据
# ==========================================

# --- 自动查找真实图片 ---
base_dir = r"D:\深度学习\projectnew\LEG\data\val\images"
# 尝试找任何 png 或 jpg
found_images = glob.glob(os.path.join(base_dir, "*.png")) + glob.glob(os.path.join(base_dir, "*.jpg"))

if len(found_images) > 0:
    real_leg_img_path = found_images[0] # 拿到第一张图
    print(f"找到图片: {real_leg_img_path}")
else:
    print(f"警告: 在 {base_dir} 下没找到图片，将使用模拟背景。")
    real_leg_img_path = None

# Leg 坐标 (0001.json)
leg1_p1 = [211.7, 426.3]; leg1_p2 = [379.1, 395.3]
leg1_mask = create_mask_from_points(leg1_p1, leg1_p2, width=25)
leg2_p1 = [223.9, 448.9]; leg2_p2 = [439.4, 427.9]
leg2_mask = create_mask_from_points(leg2_p1, leg2_p2, width=20)

# 其他部位模拟数据
femur_mask = np.array([[354, 214], [378, 211], [428, 217], [484, 216], [549, 217], [589, 209], [612, 208], [599, 217], [574, 225], [530, 231], [481, 231], [433, 230], [394, 229], [360, 222]])
femur_p1, femur_p2 = find_endpoints_from_mask(femur_mask)

humerus_p1 = [300, 300]; humerus_p2 = [600, 350]
humerus_mask = create_mask_from_points(humerus_p1, humerus_p2, width=35)

forearm1_p1 = [280, 500]; forearm1_p2 = [600, 480]
forearm1_mask = create_mask_from_points(forearm1_p1, forearm1_p2, width=22)
forearm2_p1 = [300, 580]; forearm2_p2 = [580, 560]
forearm2_mask = create_mask_from_points(forearm2_p1, forearm2_p2, width=20)

# 数据打包
dataset = [
    {'title': '(a) Femur', 'type': 'simulated', 'items': [{'mask': femur_mask, 'p1': femur_p1, 'p2': femur_p2}]},
    {'title': '(b) Humerus', 'type': 'simulated', 'items': [{'mask': humerus_mask, 'p1': humerus_p1, 'p2': humerus_p2}]},
    {'title': '(c) Leg (Tibia-Fibula)', 'type': 'real', 'image_path': real_leg_img_path, 
     'items': [{'mask': leg1_mask, 'p1': leg1_p1, 'p2': leg1_p2}, {'mask': leg2_mask, 'p1': leg2_p1, 'p2': leg2_p2}]},
    {'title': '(d) Forearm (Radius-Ulna)', 'type': 'simulated', 
     'items': [{'mask': forearm1_mask, 'p1': forearm1_p1, 'p2': forearm1_p2}, {'mask': forearm2_mask, 'p1': forearm2_p1, 'p2': forearm2_p2}]}
]

# ==========================================
# 3. 绘图主程序
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)
axes = axes.flatten()

for i, data in enumerate(dataset):
    ax = axes[i]
    img = None
    
    # 尝试加载真实图像
    if data['type'] == 'real' and data['image_path']:
        img = cv_imread_safe(data['image_path']) # 使用安全的中文路径读取方法
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            print(f"无法读取图片: {data['image_path']}")
    
    # 如果没图或读取失败，使用模拟背景
    if img is None:
        img_gray = generate_ultrasound_bg()
        img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        
    ax.imshow(img)
    
    # 绘制标注
    for item in data['items']:
        poly = patches.Polygon(item['mask'], closed=True, facecolor=(0, 1, 1, 0.25), edgecolor=(0, 1, 1, 0.8), linewidth=1.2)
        ax.add_patch(poly)
        ax.plot([item['p1'][0], item['p2'][0]], [item['p1'][1], item['p2'][1]], color='yellow', linestyle='--', linewidth=0.8, alpha=0.7)
        for p in [item['p1'], item['p2']]:
            ax.scatter(p[0], p[1], c='yellow', s=120, marker='*', edgecolors='black', linewidth=0.5, zorder=10)

    ax.set_title(data['title'], fontsize=12, fontweight='bold', y=-0.1)
    ax.axis('off')

plt.tight_layout()
plt.savefig('dataset_vis_final.pdf', bbox_inches='tight', pad_inches=0.1)
plt.savefig('dataset_vis_final.png', bbox_inches='tight', pad_inches=0.1)
print("绘图完成！已保存为 dataset_vis_final.pdf")
plt.show()