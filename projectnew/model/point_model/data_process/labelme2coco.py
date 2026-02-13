import os
import json



class_list = {
    'supercategory': 'FL',
    'id': 1,
    'name': 'FL',
    'keypoints': ['FL'],
    'skeleton': [[0, 1]]
}
def sort_points_by_x(input_list):
    # 从输入列表中提取两个点的坐标
    x1, y1, x2, y2 = input_list[0], input_list[1], input_list[3], input_list[4]
    # 根据 x 坐标的大小进行判断
    if x1 < x2:
        # 如果 x1 小于 x2，则直接返回原顺序
        return [x1, y1, 2, x2, y2, 2]
    else:
        # 如果 x1 大于等于 x2，则交换两个点的顺序
        return [x2, y2,2, x1, y1,2]

def process_single_json(labelme, image_id=1):
    coco_annotations = []
    # 初始化关键点列表
    keypoints_list = []
    for each_ann in labelme['shapes']:
        if each_ann['shape_type'] == 'point':
            label = each_ann['label']
            if label in class_list['keypoints']:
                # 收集所有符合条件的关键点坐标
                keypoints_list.extend(each_ann['points'][0] + [2])  # 2 表示可见
    
    keypoints_list = sort_points_by_x(keypoints_list)
    
    # 创建 annotation 字典
    bbox_dict = {
        'category_id': 1,
        'image_id': image_id,
        'id': image_id,  # 使用 image_id 作为 annotation ID
        'iscrowd': 0,
        # 关键点数量
        'num_keypoints': len(keypoints_list) // 3,
        'keypoints': keypoints_list
    }

    coco_annotations.append(bbox_dict)
    return coco_annotations


def process_folder():
    IMG_ID = 0
    coco['images'] = []
    coco['annotations'] = []
    dir_list = os.listdir(Dataset_root)
    dir_list.sort()
    print(dir_list)
    for labelme_json in dir_list:
        if labelme_json.endswith('.json'):
            with open(os.path.join(Dataset_root, labelme_json), 'r', encoding='utf-8') as f:
                labelme = json.load(f)
                print(f"正在处理 {labelme['imagePath']}")
                img_dict = {
                    'file_name': labelme['imagePath'].split('\\')[-1],
                    'height': labelme['imageHeight'],
                    'width': labelme['imageWidth'],
                    'id': IMG_ID
                }
                coco['images'].append(img_dict)

                coco_annotations = process_single_json(labelme, image_id=IMG_ID)
                #print(coco_annotations,IMG_ID)
                coco['annotations'].extend(coco_annotations)

                IMG_ID += 1



coco = {}
coco['categories'] = [class_list]
Dataset_root = '/home/sunchao/chenqiuhua/final_version/FL_1/data/val/points_json'#待转换的val labelme json 目录
process_folder()
coco_path = '/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/train/annotations/val_coco.json'#val coco目录

with open(coco_path, 'w') as f:
    json.dump(coco, f, indent=2)

print(f"COCO格式数据已保存到 {coco_path}")

coco = {}
coco['categories'] = [class_list]
Dataset_root = '/home/sunchao/chenqiuhua/final_version/FL_1/data/train/points_json'#待转换的train labelme json 目录
process_folder()
coco_path = '/home/sunchao/chenqiuhua/final_version/FL_1/model/point_model/data/train/annotations/train_coco.json'#train coco目录

with open(coco_path, 'w') as f:
    json.dump(coco, f, indent=2)

print(f"COCO格式数据已保存到 {coco_path}")