import copy
import os
import json
import torch
import numpy as np
import cv2
import torch.utils.data as data
from pycocotools.coco import COCO
from torchvision import transforms

class CocoKeypoint(data.Dataset):
    def __init__(self,
                 root,
                 dataset="train",
                 years="2025",
                 ctransforms=None,
                 det_json_path=None,
                 fixed_size=(256, 192),
                 gt_json_path = None,
                 initial_points_json=None):
        super().__init__()
        assert dataset in ["train", "val"], 'dataset must be in ["train", "val"]'
        anno_file = f"{dataset}_coco.json"
        assert os.path.exists(root), "file '{}' does not exist.".format(root)
        if dataset == "train":
            self.img_root = os.path.join(root, "train/images")
            self.initial_points_json = os.path.join(initial_points_json,'train_keypoints.json')
        elif dataset == "val":
            self.img_root = os.path.join(root, "val/images")
            self.initial_points_json = os.path.join(initial_points_json,'val_keypoints.json')
        assert os.path.exists(self.img_root), "path '{}' does not exist.".format(self.img_root)
        self.anno_path = os.path.join(gt_json_path, "annotations", anno_file)
        assert os.path.exists(self.anno_path), "file '{}' does not exist.".format(self.anno_path)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((256, 192)),  # Replace with your desired size
            
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.fixed_size = fixed_size
        self.mode = dataset
        self.coco = COCO(self.anno_path)
        img_ids = list(sorted(self.coco.imgs.keys()))

        if det_json_path is not None:
            det = self.coco.loadRes(det_json_path)
        else:
            det = self.coco

        self.valid_person_list = []
        obj_idx = 0
        for img_id in img_ids:
            img_info = self.coco.loadImgs(img_id)[0]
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
                    "image_path": os.path.join(self.img_root, img_info["file_name"]),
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

                self.valid_person_list.append(info)
                obj_idx += 1

        # Load initial points from the provided JSON file
        if self.initial_points_json is not None:
            with open(self.initial_points_json, 'r') as f:
                self.initial_points_data = json.load(f)
        else:
            self.initial_points_data = []

    def __getitem__(self, idx):
        target = copy.deepcopy(self.valid_person_list[idx])
        initial_points = self.get_initial_points(target["image_path"])

        image = cv2.imread(target["image_path"])
        target_points = target["keypoints"]
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        new_h, new_w = self.fixed_size

        # Scale the points
        scale_x = new_w / w
        scale_y = new_h / h
        initial_points = np.array(initial_points).reshape((2, 2))
        initial_points = np.array(initial_points) * [scale_x, scale_y]
        target_points = target_points * [scale_x, scale_y]

        if self.transform is not None:
            image = self.transform(image)

        # image = torch.randn(image.size())
        return image, initial_points, target_points

    def __len__(self):
        return len(self.valid_person_list)

    def get_initial_points(self, image_path):
        file_name = os.path.basename(image_path)
        for data in self.initial_points_data:
            if data["filename"] == file_name:
                return data["keypoints"]
        return [0, 0, 0, 0]  # Default value if not found

    @staticmethod
    def collate_fn(batch):
        imgs_tuple, initial_points_tuple, targets_tuple = tuple(zip(*batch))
        imgs_tensor = torch.stack(imgs_tuple)
        return imgs_tensor, initial_points_tuple, targets_tuple

if __name__ == '__main__':
    train = CocoKeypoint(
        "/dat02/suhang/dataset/BPD_point",
        dataset="train",
        gt_json_path="/dat02/suhang/HRNet/data/coco2020/",
        initial_points_json="/dat02/suhang/dataset/BPD_point/"
    )
    print(len(train))
    t = train[0]
    print(t)
