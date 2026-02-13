import os
import time
import torch
from torchvision import transforms
import numpy as np
from PIL import Image
import cv2
import json
from src.model_empty import U2Net, u2net_full, u2net_lite
from scipy.ndimage import label, find_objects
from scipy.spatial import ConvexHull


def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()


def get_color_map(num_classes):
    """
    返回一个为每个类别指定颜色的映射
    """
    color_map = np.zeros((num_classes, 3), dtype=np.uint8)
    color_map[0] = [0, 0, 0]  # 类别0 (黑色, 背景)
    color_map[1] = [255, 0, 0]  # 类别1 (红色)
    if num_classes > 3:
        color_map[3] = [0, 0, 255]  # 类别3 (蓝色)
    if num_classes > 4:
        color_map[4] = [255, 255, 0]  # 类别4 (黄色)
    if num_classes > 5:
        color_map[5] = [0, 255, 255]  # 类别5 (青色)
    return color_map


def compute_farthest_points(mask):
    farthest_points = []
    mask_np = mask.squeeze().cpu().numpy().astype(np.uint8)
    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        farthest_points.append([0, 0, 0, 0])
        return torch.tensor(farthest_points).to(mask.device)

    max_contour = max(contours, key=cv2.contourArea)
    coords = max_contour[:, 0]

    if len(coords) < 2:
        farthest_points.append([0, 0, 0, 0])
        return torch.tensor(farthest_points).to(mask.device)

    max_distance = 0
    point_a = None
    point_b = None

    for j in range(len(coords)):
        for k in range(j + 1, len(coords)):
            dist = np.linalg.norm(coords[j] - coords[k])
            if dist > max_distance:
                max_distance = dist
                point_a = coords[j]
                point_b = coords[k]
    if point_a[0] > point_b[0]:
        print(f"error pa:{point_a} pb:{point_b}")
    farthest_points.append([point_a[0], point_a[1], point_b[0], point_b[1]])
    return torch.tensor(farthest_points).to(mask.device)


def postprocess_image(mask):
    img_bin = (mask != 0).astype(np.uint8)

    # 开运算（移除小噪声） + 闭运算（填补小孔）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    img_bin = cv2.morphologyEx(img_bin, cv2.MORPH_OPEN, kernel)
    img_bin = cv2.morphologyEx(img_bin, cv2.MORPH_CLOSE, kernel)

    # 保留两个最大连通组件
    img_bin = retain_largest_components(img_bin, 2)
    mask = img_bin * mask

    # 对剩余连通组件做处理
    mask = swap(swap(mask))
    mask = check(mask)

    return mask


def retain_largest_components(mask, num_components):
       # 保留num_components数量的连通组件
    mask_np = mask.copy()
    labels_im, num_labels = label(mask_np)
    pixel_num = {}
    for label_num in range(1, num_labels + 1):
        pixel_num[label_num] = np.sum(labels_im == label_num)
    pixel_num = sorted(pixel_num.items(), key=lambda x: x[1], reverse=True)

    for idx, (pixel_value, pixel_count) in enumerate(pixel_num):
        if idx < num_components:
            continue
        else:
            mask[labels_im == pixel_value] = 0

    return mask


def swap(mask):
    if len(np.unique(mask)) < 3:
        return mask
    tmp1 = (mask == 1).astype(np.uint8)
    labels_im, num_labels = label(tmp1)
    pixel_num = {}
    for label_num in range(1, num_labels + 1):
        pixel_num[label_num] = np.sum(labels_im == label_num)
    pixel_num = sorted(pixel_num.items(), key=lambda x: x[1], reverse=True)
    max_pixel_value = pixel_num[0][0]
    tmp1[(labels_im != max_pixel_value) & (labels_im != 0)] = 2

    tmp2 = (mask == 2).astype(np.uint8)
    labels_im, num_labels = label(tmp2)
    pixel_num = {}
    for label_num in range(1, num_labels + 1):
        pixel_num[label_num] = np.sum(labels_im == label_num)
    pixel_num = sorted(pixel_num.items(), key=lambda x: x[1], reverse=True)
    max_pixel_value = pixel_num[0][0]
    tmp2[(labels_im != max_pixel_value) & (labels_im != 0)] = 2

    mask[tmp1 == 1] = 1
    mask[tmp1 == 2] = 2
    mask[tmp2 == 1] = 2
    mask[tmp2 == 2] = 1

    return mask


def check(mask):
    result = np.zeros_like(mask, dtype=np.uint8)
    for i in [1, 2]:
        # 分别保留最大连通组件
        region = retain_largest_components((mask == i).astype(np.uint8), 1)
        result[region == 1] = i

    return result


def process_image(img_path, model, device, classes, original_size, mean, std, output_dir):
    """
    处理单张图像并将掩码叠加到原图上
    :param img_path: 输入图像路径
    :param model: 训练好的模型
    :param device: 计算设备
    :param classes: 类别数
    :param original_size: 原图的大小，用于调整掩码大小
    :param mean: 图像归一化均值
    :param std: 图像归一化标准差
    :param output_dir: 输出结果的文件夹路径
    :return: 文件名和关键点
    """
    original_img = Image.open(img_path).convert('RGB')
    original_size = original_img.size

    data_transform = transforms.Compose([transforms.ToTensor(),
                                         transforms.Resize((384, 384)),
                                         transforms.Normalize(mean=mean, std=std)])
    img = data_transform(original_img)
    img = torch.unsqueeze(img, dim=0)

    model.eval()
    with torch.no_grad():
        output = model(img.to(device))
        prediction = output['out'].argmax(1).squeeze(0)
        prediction = prediction.to("cpu").numpy().astype(np.uint8)

        # 后处理
        prediction = postprocess_image(prediction)

        color_map = get_color_map(classes)
        colored_mask = color_map[prediction]

        colored_mask_img = Image.fromarray(colored_mask)
        colored_mask_img_resized = colored_mask_img.resize(original_size, Image.BILINEAR)

        original_img = np.array(original_img)
        result_img = np.array(colored_mask_img_resized)

        alpha = 0.2
        combined_img = cv2.addWeighted(original_img, 1 - alpha, result_img, alpha, 0)

        mask_transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.ToTensor(),
            lambda x: (x > 0).float()
        ])
        mask = mask_transform(colored_mask_img_resized)

        farthest_points = compute_farthest_points(mask)
        farthest_points = farthest_points.cpu().numpy().flatten()
        
        x1, y1, x2, y2 = map(float, farthest_points)

        # color = (255, 255, 0)
        # radius = 5
        # thickness = -1
        # cv2.circle(combined_img, (int(x1), int(y1)), radius, color, thickness)
        # cv2.circle(combined_img, (int(x2), int(y2)), radius, color, thickness)

        output_path = os.path.join(output_dir, f"{os.path.basename(img_path)}")
        combined_img_pil = Image.fromarray(combined_img)
        combined_img_pil.save(output_path)
        print(f"Saved combined image to {output_path}")

        # Return filename and keypoints
        if x1 < x2:
            return {
                "filename": os.path.basename(img_path),
                "keypoints": [float(x1), float(y1), float(x2), float(y2)]
            }  
        else :
            return{
            "filename": os.path.basename(img_path),
            "keypoints": [float(x2), float(y2), float(x1), float(y1)]
            }

def batch_process(image_dir, model, device, classes, mean, std, output_dir, output_json_dir):
    """
    批量处理指定目录中的所有图像，并将掩码叠加到原图上
    :param image_dir: 输入图像文件夹路径
    :param model: 训练好的模型
    :param device: 计算设备
    :param classes: 类别数
    :param mean: 图像归一化均值
    :param std: 图像归一化标准差
    :param output_dir: 输出结果的文件夹路径
    """
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.png') or f.endswith('.jpg')]
    image_files.sort()
    results = []

    for image_file in image_files:
        img_path = os.path.join(image_dir, image_file)
        result = process_image(img_path, model, device, classes, None, mean, std, output_dir)
        #print(result)
        results.append(result)

    # Save results to a JSON file
    # json_path = os.path.join(output_json_dir, "keypoints.json")
    with open(output_json_dir, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Saved keypoints to {output_json_dir}")


def main():
    classes = 2
    weights_path = "/home/sunchao/chenqiuhua/final_version/FL_1/model/unet/multi_train/best_model_FL.pth"  # val
    image_dir1 = "/home/sunchao/chenqiuhua/final_version/FL_1/data/val/images"  # val
    output_dir1 = "/home/sunchao/chenqiuhua/final_version/FL_1/model/unet/val_result/val_FL"  # val
    output_json_dir1 = "/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/train/initialpoints/val_keypoints.json"  # val
    image_dir2 = "/home/sunchao/chenqiuhua/final_version/FL_1/data/train/images"  # train
    output_dir2 = "/home/sunchao/chenqiuhua/final_version/FL_1/model/unet/val_result/train_FL"  # train
    output_json_dir2 = "/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/train/initialpoints/train_keypoints.json"  # train

    assert os.path.exists(weights_path), f"weights {weights_path} not found."
    assert os.path.exists(image_dir1), f"image directory {image_dir1} not found."
    assert os.path.exists(image_dir2), f"image directory {image_dir2} not found."
    assert os.path.exists(output_dir1), f"image directory {output_dir1} not found."
    assert os.path.exists(output_dir2), f"image directory {output_dir2} not found."

    # 创建输出目录（如果不存在）
    if not os.path.exists(output_dir1):
        os.makedirs(output_dir1)
    if not os.path.exists(output_dir2):
        os.makedirs(output_dir2)

    mean = (0.709, 0.381, 0.224)
    std = (0.127, 0.079, 0.043)

    # 获取设备
    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    # 创建模型
    model = u2net_full(out_ch=classes)  # 根据你的任务选择合适的模型

    # 加载模型权重
    model.load_state_dict(torch.load(weights_path, map_location='cpu')['model'])
    model.to(device)

    # 批量处理图像
    batch_process(image_dir1, model, device, classes, mean, std, output_dir1, output_json_dir1)
    batch_process(image_dir2, model, device, classes, mean, std, output_dir2, output_json_dir2)


if __name__ == '__main__':
    main()