import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset


class DriveDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None):
        super(DriveDataset, self).__init__()
        if train:
            self.image_root = os.path.join(root, "train", "images")
            self.mask_root = os.path.join(root, "train", "masks_bones")
            ##################
            self.blend_mask = os.path.join(root, "train", "masks_forearm")
        else:
            self.image_root = os.path.join(root, "val", "images")
            self.mask_root = os.path.join(root, "val", "masks_bones")
            ##################
            self.blend_mask = os.path.join(root,  "val", "masks_forearm")

        assert os.path.exists(self.image_root), f"path '{self.image_root}' does not exist."
        assert os.path.exists(self.mask_root), f"path '{self.mask_root}' does not exist."

        image_names = [p for p in os.listdir(self.image_root) if p.endswith(".png")]
        mask_names = [p for p in os.listdir(self.mask_root) if p.endswith(".png")]
        ##############
        blend_mask_names = [p for p in os.listdir(self.blend_mask) if p.endswith(".png")]
        assert len(image_names) > 0, f"not find any images in {self.image_root}."

        self.transforms = transforms
        self.images_path = [os.path.join(self.image_root, n) for n in image_names]
        self.masks_path = [os.path.join(self.mask_root, n) for n in mask_names]
        ###############
        self.blend_masks_path = [os.path.join(self.blend_mask, n) for n in blend_mask_names]

    def __getitem__(self, idx):
        # Load the image and mask
        img = Image.open(self.images_path[idx]).convert('RGB')
        mask = Image.open(self.masks_path[idx]).convert('L')  # Assuming single-channel mask (grayscale)
        blend_mask = Image.open(self.blend_masks_path[idx]).convert('L')

        img = self.blend(img, blend_mask)

        # Convert the mask to numpy array
        # mask = np.array(mask)

        # 获取掩码中独特的灰度值
        # unique_values = np.unique(mask)
        
        # # 创建映射，映射到 [0, 1, 2, ...] 的标签
        # value_to_label = {value: i for i, value in enumerate(unique_values)}

        # # 将掩码的每个灰度值替换为新的标签
        # new_mask = np.array([[value_to_label[val] for val in row] for row in mask])

        # # 将新的标签图像转换回PIL格式
        # new_mask = Image.fromarray(new_mask.astype(np.uint8))

        # Optionally apply transformations
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)
        
        

        return img, mask

    def __len__(self):
        return len(self.images_path)

    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        return batched_imgs, batched_targets

    def blend(self, image, mask):
        image = np.array(image)
        mask = np.array(mask)
        image[mask == 0] = 0
        return Image.fromarray(image)



def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs
