import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from model import resnet50  # 请根据实际情况导入你的模型
from tqdm import tqdm
import json
from pycocotools.coco import COCO
import pandas as pd

def ensure_leftmost_2(points):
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

def ensure_leftmost_3(points):
    p1, p2 = points
    if p1[0] > p2[0]:
        # 交换两个点的位置
        points = [p2, p1]
        points = np.array(points)
    return points


# 加载GTkeypoints
def load_gtkeypoints(anno_path, image_folder):
    coco = COCO(anno_path)
    img_ids = list(sorted(coco.imgs.keys()))
    det = coco
    valid_person_list = []
    det_json_path = None
    obj_idx = 0
    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        ann_ids = det.getAnnIds(imgIds=img_id)
        anns = det.loadAnns(ann_ids)
        for ann in anns:
            # only save person class
            if ann["category_id"] != 1:
                print(f'warning: find not support id: {ann["category_id"]}, only support id: 1 (person)')
                continue

            # COCO_val2017_detections_AP_H_56_person.json文件中只有det信息，没有keypoint信息，跳过检查
            if det_json_path is None:
                # skip objs without keypoints annotation
                if "keypoints" not in ann:
                    continue
                if max(ann["keypoints"]) == 0:
                    continue

            #xmin, ymin, w, h = ann['bbox']
            # Use only valid bounding boxes
            #if w > 0 and h > 0:
            info = {
                #"box": [xmin, ymin, w, h],
                "image_path": img_info["file_name"],
                "image_id": img_id,
                "image_width": img_info['width'],
                "image_height": img_info['height'],
                #"obj_origin_hw": [h, w],
                "obj_index": obj_idx,
                "score": ann["score"] if "score" in ann else 1.
            }

            # COCO_val2017_detections_AP_H_56_person.json文件中只有det信息，没有keypoint信息，跳过
            if det_json_path is None:
                keypoints = np.array(ann["keypoints"]).reshape([-1, 3])
                visible = keypoints[:, 2]
                keypoints = keypoints[:, :2]
                info["keypoints"] = keypoints

            valid_person_list.append(info)
            obj_idx += 1
    return valid_person_list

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
def draw_and_save(image_path, predicted_points, gt_points, initial_points, save_path):
    image = cv2.imread(image_path)

    if len(predicted_points) == 2:
        p1 = (int(predicted_points[0][0]), int(predicted_points[0][1]))
        p2 = (int(predicted_points[1][0]), int(predicted_points[1][1]))

        # 用青色点标记点
        circle_radius = 5
        circle_color = (255, 255, 0)  # 青色
        cv2.circle(image, p1, circle_radius, circle_color, -1)
        cv2.circle(image, p2, circle_radius, circle_color, -1)

        # 在两个点之间用青色虚线连接
        lineType = cv2.LINE_AA
        thickness = 2
        line_color = (255, 255, 0)  # 青色
        line_length = 5
        gap_length = 10
        start_point = p1
        end_point = p2
        vector = (end_point[0] - start_point[0], end_point[1] - start_point[1])
        length = np.linalg.norm(vector)
        num_segments = int(length / (line_length + gap_length))
        for i in range(num_segments):
            start = (int(start_point[0] + i * (line_length + gap_length) * vector[0] / length),
                     int(start_point[1] + i * (line_length + gap_length) * vector[1] / length))
            end = (int(start_point[0] + (i * (line_length + gap_length) + line_length) * vector[0] / length),
                   int(start_point[1] + (i * (line_length + gap_length) + line_length) * vector[1] / length))
            cv2.line(image, start, end, line_color, thickness, lineType)

    cv2.imwrite(save_path, image)
    print(f"Saved image with predicted points to {save_path}")

# 计算距离
def calculate_distances(points):
    p1, p2 = points
    distance = np.sqrt(np.sum((np.array(p1) - np.array(p2)) ** 2))
    return distance

# 主函数
def main():
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    set_path = "./data/pre"
    weights_path = "./weights/point_model.pth"
    image_folder = os.path.join(set_path, "img")
    save_folder = os.path.join(set_path, "train_offset_point")
    result_path = os.path.join(set_path, "train_results.xlsx")
    output_json_dir = os.path.join(set_path, "predicted_keypoints.json")  # 定义 JSON 文件路径

    input_size = (256, 192)  # 模型输入的图像大小

    initial_points_json = os.path.join(set_path, "train_keypoints.json")
    gt_points_json = os.path.join(set_path, "train_coco.json")
    gt_keypoints_list = load_gtkeypoints(gt_points_json, image_folder)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(input_size),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    model = load_model(weights_path, device)

    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    image_files = [f for f in sorted(os.listdir(image_folder)) if f.endswith(('jpg', 'jpeg', 'png'))]

    # 加载初始点
    with open(initial_points_json, 'r') as f:
        initial_points_list = json.load(f)

    json_results = []

    for image_file in tqdm(image_files):
        image_path = os.path.join(image_folder, image_file)
        save_path = os.path.join(save_folder, image_file)
        image = cv2.imread(image_path)
        original_size = image.shape[:2]

        # 获取文件名对应的初始点
        initial_points = []
        for item in initial_points_list:
            if item["filename"] == image_file:
                initial_points = item["keypoints"]
                break

        initial_points = ensure_leftmost_2(initial_points)

        # 获取文件名对应的真实 keypoints
        gt_points = []
        for item in gt_keypoints_list:
            if os.path.basename(item["image_path"]) == image_file:
                gt_points = item["keypoints"]
                break

        gt_points = ensure_leftmost_3(gt_points)

        # 如果有初始点就计算
        if len(initial_points) > 0 and len(gt_points) > 0:

            predicted_points = predict_image(model, image_path, device, transform, input_size, original_size, initial_points)
            draw_and_save(image_path, predicted_points, gt_points, initial_points, save_path)

            # 计算距离
            gt_distance = calculate_distances(gt_points)
            pred_distance = calculate_distances(predicted_points)

            # 整理成符合 JSON 格式的数据
            flat_predicted_points = [float(val) for sublist in predicted_points for val in sublist]
            json_results.append({
                "filename": image_file,
                "keypoints": flat_predicted_points
            })
        else:
            print(f"No initial points or GT points found for {image_file}, skipping.")

    # 保存结果到 Excel
    df = pd.DataFrame({
        "file_name": [res["filename"] for res in json_results],
        "predicted_points": [res["keypoints"] for res in json_results]
    })
    df.to_excel(result_path, index=False)
    print("Results saved to {}".format(result_path))

    # 保存预测结果到 JSON 文件
    with open(output_json_dir, 'w') as f:
        json.dump(json_results, f, indent=4)
    print(f"Predicted keypoints saved to {output_json_dir}")

if __name__ == "__main__":
    main()