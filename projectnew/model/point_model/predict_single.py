import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from model import resnet50  # 请根据实际情况导入你的模型
from tqdm import tqdm
import json
import pandas as pd
def ensure_leftmost(points):
    # print(points)
    p = []
    if points[0] > points[2]:
        # 交换两个点的位置
        p.append(points[2])
        p.append(points[3])
        p.append(points[0])
        p.append(points[1])
        return p
    else:
        return points
# 加载训练好的模型
def load_model(weights_path, device, num_classes=4):
    model = resnet50(num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model
# 预测单张图像
def predict_image(model, image_path, device, transform, input_size, original_size, initial_points):
    # 加载图像并预处理
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = original_size
    input_image = transform(image_rgb)
    input_image = input_image.unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_image).cpu().numpy().reshape(-1, 2)
    # 预测的偏移量加上 initial_points
    # makesure_point_pre(initial_points)
    # print(f'ini_points:{initial_points}')
    np_ini = np.array(initial_points).reshape(-1, 2)
    # 将预测点转换回原始尺寸
    scale_x = w / input_size[1]
    scale_y = h / input_size[0]
    output *= [scale_x, scale_y]
    predicted_points = output + np_ini
    return predicted_points
# 在图像上绘制点并保存
def draw_and_save(image_path, predicted_points, save_path):
    image = cv2.imread(image_path)
    for point in predicted_points:
        # print(point)
        x, y = int(point[0]), int(point[1])
        # label = f"Pre_P{i+1}"
        # cv2.putText(image, label, (x+20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)  # 添加文字标签
        cv2.circle(image, (x, y), 3, (255, 255, 0), -1)
        i = i+1
    cv2.imwrite(save_path, image)
    print(f"Saved image with predicted points to {save_path}")
# 计算距离
def calculate_distances(points):
    p1, p2 = points
    distance = np.sqrt(np.sum((np.array(p1) - np.array(p2)) ** 2))
    return distance
# 主函数
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    set_path = "./data/pre"
    weights_path = "./weights/point_model.pth"
    image_folder = os.path.join(set_path, "img")
    save_folder = os.path.join(set_path, "train_offset_point")
    input_size = (256, 192)  # 模型输入的图像大小
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(input_size),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    model = load_model(weights_path, device)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    # 加载图像
    image_file = "0000_0000.png"
    image_path = os.path.join(image_folder, image_file)
    save_path = os.path.join(save_folder, image_file)
    image = cv2.imread(image_path)
    original_size = image.shape[:2]
    # 获取文件名对应的初始点
    initial_points = [246.0,121.0,778.0,127.0] #初始点
    initial_points = ensure_leftmost(initial_points)
    # 如果有初始点就计算
    predicted_points = predict_image(model, image_path, device, transform, input_size, original_size, initial_points)
    draw_and_save(image_path, predicted_points, save_path)
    # 计算距离
    pred_distance = calculate_distances(predicted_points)
    # 保存结果
    print(f'pred_distance = {pred_distance}')

if __name__ == "__main__":
    main()
