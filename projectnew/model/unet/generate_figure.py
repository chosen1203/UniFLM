import os
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw  # 新增 ImageDraw 用于涂黑信息
from torchvision import transforms

# =========================================================
# 0. 配置区域
# =========================================================
# 图片和模型路径
IMG_DIR = r"D:\深度学习\project\torch\torch\FL\data\train\images"
WEIGHT_PATH = "save_weights/best_model.pth"
SAVE_PDF_PATH = "visual_results_masked_padded.pdf"

# 运行参数
FORCE_CPU = False 
INPUT_SIZE = (320, 320)  

# 【修改1】裁剪参数优化
CROP_THRESHOLD = 15      # 黑色阈值
CROP_PADDING = 30        # 【新】向外扩充 30 像素，防止切到骨头边缘

# 【修改2】顶部打码参数
TOP_MASK_HEIGHT = 45     # 【新】将图片顶部 45 像素涂黑（遮挡文字信息）

# 【修改3】边缘光晕清洗
EDGE_MARGIN = 40         # 去除热力图边缘伪影的宽度

# =========================================================
# 1. 导入模型
# =========================================================
try:
    from src import u2net_lite as ModelClass
except ImportError:
    try:
        from src.unet import u2net_lite as ModelClass
    except ImportError:
        print("错误：无法导入 u2net_lite。请确认代码运行目录下包含 src 文件夹。")
        exit()

# =========================================================
# 2. Grad-CAM 工具类
# =========================================================
class SegmentationGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self.handles = []
        self.handles.append(target_layer.register_forward_hook(self.save_activation))
        self.handles.append(target_layer.register_full_backward_hook(self.save_gradient))

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x):
        output = self.model(x)
        if isinstance(output, (tuple, list)):
            output = output[0]
        elif isinstance(output, dict):
            output = output['out']
            
        self.model.zero_grad()
        if output.shape[1] > 1:
            target = output[:, 1, :, :] 
        else:
            target = output
            
        score = torch.sum(target)
        score.backward(retain_graph=True)

        gradients = self.gradients
        activations = self.activations
        
        if gradients is None or activations is None:
            return np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)

        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        cam = cam.detach().cpu().numpy()[0, 0, :, :]
        cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        return cam

# =========================================================
# 3. 辅助函数
# =========================================================
def overlay_heatmap(img_rgb, heatmap, alpha=0.6):
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(heatmap_color, alpha, img_rgb, 1-alpha, 0)

def mask_top_info(img_pil, height=40):
    """
    【新功能】强制涂黑顶部区域，遮挡文字信息
    """
    if height <= 0:
        return img_pil
    draw = ImageDraw.Draw(img_pil)
    # 绘制黑色矩形 (x0, y0, x1, y1)
    draw.rectangle([(0, 0), (img_pil.width, height)], fill=0)
    return img_pil

def crop_valid_region(img_pil, mask_pil=None, tol=10, padding=20):
    """
    自动去除黑边，并增加 Padding 防止切到骨头
    """
    img_np = np.array(img_pil)
    
    if len(img_np.shape) == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_np

    mask_region = gray > tol
    
    if not np.any(mask_region):
        return img_pil, mask_pil 

    rows = np.any(mask_region, axis=1)
    cols = np.any(mask_region, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    # 【修改点】应用 Padding，向外扩张
    rmin = max(0, rmin - padding)
    rmax = min(img_np.shape[0], rmax + padding)
    cmin = max(0, cmin - padding)
    cmax = min(img_np.shape[1], cmax + padding)
    
    img_cropped = img_pil.crop((cmin, rmin, cmax + 1, rmax + 1))
    
    mask_cropped = None
    if mask_pil is not None:
        mask_cropped = mask_pil.crop((cmin, rmin, cmax + 1, rmax + 1))
        
    return img_cropped, mask_cropped

def find_mask_path(img_path):
    parent_dir = os.path.dirname(img_path) 
    root_dir = os.path.dirname(parent_dir) 
    target_mask_dirs = ["masks_bones", "masks_forearm", "masks"] 
    
    filename = os.path.basename(img_path)
    base_name = os.path.splitext(filename)[0]
    possible_suffixes = [".png", ".bmp", ".jpg", ".tif", ".gif", "_mask.gif", "_mask.png", "_mask.jpg"]
    
    for mask_folder in target_mask_dirs:
        search_dir = os.path.join(root_dir, mask_folder)
        if not os.path.exists(search_dir):
            continue
        for suffix in possible_suffixes:
            try_path = os.path.join(search_dir, base_name + suffix)
            if os.path.exists(try_path): return try_path
            try_path = os.path.join(search_dir, base_name + "_mask" + suffix)
            if os.path.exists(try_path): return try_path
    return None

# =========================================================
# 4. 主程序
# =========================================================
def generate_pdf():
    NUM_CLASSES = 3
    MEAN = (0.709, 0.381, 0.224)
    STD = (0.127, 0.079, 0.043)
    
    if FORCE_CPU:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device}")

    # 1. 加载模型
    try:
        model = ModelClass(out_ch=NUM_CLASSES)
    except TypeError:
        model = ModelClass(num_classes=NUM_CLASSES)
    model.to(device)

    if os.path.exists(WEIGHT_PATH):
        checkpoint = torch.load(WEIGHT_PATH, map_location=device)
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"错误：找不到权重 {WEIGHT_PATH}")
        return

    model.eval()

    # 2. 注册多层钩子
    print("3. 注册 Grad-CAM 钩子...")
    cam_extractor_1 = SegmentationGradCAM(model, model.decode_modules[3]) # Deep
    cam_extractor_2 = SegmentationGradCAM(model, model.decode_modules[2]) # Mid
    cam_extractor_3 = SegmentationGradCAM(model, model.decode_modules[0]) # Final

    # 3. 读取数据
    if not os.path.exists(IMG_DIR):
        print(f"错误：找不到 {IMG_DIR}")
        return
    
    valid_ext = ('.png', '.jpg', '.jpeg', '.tif', '.bmp')
    image_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(valid_ext)]
    
    if len(image_files) == 0:
        print("目录为空！")
        return
        
    image_files = image_files[:5] 
    print(f"4. 找到 {len(image_files)} 张图片，开始处理...")

    # 4. 绘图循环
    num_rows = len(image_files)
    num_cols = 5 
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 3.5 * num_rows))
    if num_rows == 1: axes = np.expand_dims(axes, axis=0)
    
    plt.subplots_adjust(wspace=0.02, hspace=0.02)
    col_titles = ["Cropped & Masked", "Decoder 1 (Deep)", "Decoder 2 (Mid)", "Decoder 3 (Final)", "GT Mask"]

    for i, img_name in enumerate(image_files):
        print(f"  处理: {img_name} ...")
        img_path = os.path.join(IMG_DIR, img_name)
        
        # --- 读取 Mask ---
        mask_path = find_mask_path(img_path)
        mask_pil = None
        if mask_path:
            try:
                mask_pil = Image.open(mask_path)
            except Exception as e:
                print(f"    Mask 读取失败: {e}")

        # --- 读取 原图 ---
        try:
            original_pil = Image.open(img_path).convert('RGB')
        except:
            continue
            
        # ==========================================
        # 步骤 1: 【新】涂黑顶部文字信息
        # ==========================================
        original_pil = mask_top_info(original_pil, height=TOP_MASK_HEIGHT)
        # 注意：Mask 通常不需要涂黑，因为 Mask 上本身就没有字

        # ==========================================
        # 步骤 2: 自动去除黑边 (带 Padding)
        # ==========================================
        # 现在传入了 padding 参数，防止切太紧
        original_pil, mask_pil = crop_valid_region(
            original_pil, mask_pil, tol=CROP_THRESHOLD, padding=CROP_PADDING
        )

        # --- Resize ---
        img_vis = original_pil.resize(INPUT_SIZE, Image.BILINEAR)
        
        # 转 Tensor
        transform_pipeline = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD)
        ])
        img_tensor = transform_pipeline(img_vis).unsqueeze(0).to(device)

        # 处理 Mask 用于显示
        if mask_pil is not None:
            mask_pil_resized = mask_pil.resize(INPUT_SIZE, Image.NEAREST)
            gt_mask_np = np.array(mask_pil_resized)
            if len(gt_mask_np.shape) == 3: gt_mask_np = gt_mask_np[:, :, 0]
            if gt_mask_np.max() > 1: gt_mask_np = gt_mask_np / 255.0
        else:
            gt_mask_np = np.zeros((INPUT_SIZE[1], INPUT_SIZE[0]))

        # --- 模型推理 ---
        try:
            map1 = cam_extractor_1(img_tensor)
            map2 = cam_extractor_2(img_tensor)
            map3 = cam_extractor_3(img_tensor)
        except torch.cuda.OutOfMemoryError:
            print("显存溢出！建议设置 FORCE_CPU = True")
            break

        # --- 显示准备 ---
        img_rgb = np.array(img_vis)
        
        # 尺寸对齐
        map1 = cv2.resize(map1, (img_rgb.shape[1], img_rgb.shape[0]))
        map2 = cv2.resize(map2, (img_rgb.shape[1], img_rgb.shape[0]))
        map3 = cv2.resize(map3, (img_rgb.shape[1], img_rgb.shape[0]))
        gt_mask_np = cv2.resize(gt_mask_np, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        # ==========================================
        # 步骤 3: 强力清洗热力图边缘光晕
        # ==========================================
        if EDGE_MARGIN > 0:
            for m in [map1, map2, map3]:
                m[:EDGE_MARGIN, :] = 0  
                m[-EDGE_MARGIN:, :] = 0 
                m[:, :EDGE_MARGIN] = 0  
                m[:, -EDGE_MARGIN:] = 0 

        # --- 绘图 ---
        ax_row = axes[i]
        
        ax_row[0].imshow(img_rgb)
        ax_row[1].imshow(overlay_heatmap(img_rgb, map1))
        ax_row[2].imshow(overlay_heatmap(img_rgb, map2))
        ax_row[3].imshow(overlay_heatmap(img_rgb, map3))
        ax_row[4].imshow(gt_mask_np, cmap='gray')

        for ax in ax_row: 
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        
        if i == 0:
            for ax, title in zip(ax_row, col_titles):
                ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
        
        if not FORCE_CPU:
            torch.cuda.empty_cache()

    plt.tight_layout(pad=0.5)
    plt.savefig(SAVE_PDF_PATH, dpi=300, bbox_inches='tight')
    print(f"5. 完成！已保存至: {SAVE_PDF_PATH}")
    
    cam_extractor_1.remove_hooks()
    cam_extractor_2.remove_hooks()
    cam_extractor_3.remove_hooks()
    
    if os.name == 'nt':
        try: os.startfile(SAVE_PDF_PATH)
        except: pass

if __name__ == "__main__":
    generate_pdf()