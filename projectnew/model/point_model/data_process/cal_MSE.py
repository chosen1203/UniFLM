import json
import numpy as np

def calculate_mse(file1_path, file2_path):
    """
    计算两个JSON文件中关键点的均方误差（MSE）
    :param file1_path: 第一个JSON文件的路径
    :param file2_path: 第二个JSON文件的路径
    :return: MSE值
    """
    # 读取JSON文件
    with open(file1_path, 'r') as f1, open(file2_path, 'r') as f2:
        data1 = json.load(f1)
        data2 = json.load(f2)

    # 提取关键点列表
    keypoints_list1 = []
    if isinstance(data1, list):
        keypoints_list1 = [item['keypoints'] for item in data1]
    elif isinstance(data1, dict) and 'annotations' in data1:
        # 处理train_coco.json的格式，提取annotations中的keypoints
        keypoints_list1 = [item['keypoints'] for item in data1['annotations']]

    keypoints_list2 = []
    if isinstance(data2, list):
        keypoints_list2 = [item['keypoints'] for item in data2]
    elif isinstance(data2, dict) and 'annotations' in data2:
        # 处理train_coco.json的格式，提取annotations中的keypoints
        keypoints_list2 = [item['keypoints'] for item in data2['annotations']]

    # 初始化误差列表
    errors = []

    # 按顺序计算误差
    min_length = min(len(keypoints_list1), len(keypoints_list2))
    for i in range(min_length):
        keypoints1 = np.array([[keypoints_list1[i][0],keypoints_list1[i][1]],[keypoints_list1[i][2],keypoints_list1[i][3]]])
        keypoints2 = np.array([[keypoints_list2[i][0],keypoints_list2[i][1]],[keypoints_list2[i][3],keypoints_list2[i][4]]])
        print(keypoints1,keypoints2)
        # 计算均方误差
        error=np.linalg.norm(keypoints1-keypoints2)
        errors.append(error)

    # 计算所有误差的平均值
    if errors:
        return np.mean(errors)
    else:
        return 0

def main(predicted_path, train_keypoints_path, train_coco_path):
    """
    主函数，计算两个MSE误差
    :param predicted_path: predicted_keypoints.json的路径
    :param train_keypoints_path: train_keypoints.json的路径
    :param train_coco_path: train_coco.json的路径
    :return: 两个MSE误差
    """
    # 计算predicted_keypoints.json与train_coco.json之间的MSE
    mse_predicted_train_coco = calculate_mse(predicted_path, train_coco_path)
    # 计算train_keypoints.json与train_coco.json之间的MSE
    mse_train_keypoints_train_coco = calculate_mse(train_keypoints_path, train_coco_path)

    return mse_predicted_train_coco, mse_train_keypoints_train_coco

if __name__ == "__main__":
    # 输入三个文件的地址
    predicted_path = "/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/pre/predicted_keypoints.json"
    train_keypoints_path = "/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/pre/train_keypoints.json"
    train_coco_path = "/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/pre/train_coco.json"

    # 计算MSE误差
    mse_predicted_train_coco, mse_train_keypoints_train_coco = main(predicted_path, train_keypoints_path, train_coco_path)

    # 输出结果
    print(f"predicted_keypoints.json与train_coco.json的MSE误差: {mse_predicted_train_coco}")
    print(f"train_keypoints.json与train_coco.json的MSE误差: {mse_train_keypoints_train_coco}")