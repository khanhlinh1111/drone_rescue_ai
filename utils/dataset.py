import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
import json
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os

class DroneDataset(Dataset):
    def __init__(self, metadata_path, img_size=512, is_train=True):
        with open(metadata_path, 'r') as f:
            self.data_list = json.load(f)
            
        self.img_size = img_size
        self.down_ratio = 32 
        self.output_size = img_size // self.down_ratio
        self.is_train = is_train
        
        if self.is_train:
            self.transform = A.Compose([
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.MotionBlur(blur_limit=5, p=0.2),
                A.Normalize(),
                ToTensorV2()
            ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
        else:
            self.transform = A.Compose([
                A.Resize(img_size, img_size),
                A.Normalize(),
                ToTensorV2()
            ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

        self.ref_transform = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.data_list)

    def gaussian_radius(self, det_size, min_overlap=0.7):
        height, width = det_size
        a1 = 1
        b1 = (height + width)
        c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
        sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
        r1 = (b1 + sq1) / 2
        return r1

    def draw_gaussian(self, heatmap, center, radius, k=1):
        diameter = 2 * radius + 1
        gaussian = self.gaussian2D((diameter, diameter), sigma=diameter / 6)
        x, y = int(center[0]), int(center[1])
        height, width = heatmap.shape[0:2]
        left, right = min(x, radius), min(width - x, radius + 1)
        top, bottom = min(y, radius), min(height - y, radius + 1)
        masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
        masked_gaussian = gaussian[int(radius - top):int(radius + bottom), int(radius - left):int(radius + right)]
        if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
            np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
        return heatmap

    def gaussian2D(self, shape, sigma=1):
        m, n = [(ss - 1.) / 2. for ss in shape]
        y, x = np.ogrid[-m:m + 1, -n:n + 1]
        h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
        h[h < np.finfo(h.dtype).eps * h.max()] = 0
        return h

    def generate_target(self, bbox):
        h, w = self.output_size, self.output_size
        hm = np.zeros((1, h, w), dtype=np.float32)
        wh = np.zeros((2, h, w), dtype=np.float32)
        offset = np.zeros((2, h, w), dtype=np.float32)
        mask = np.zeros((1, h, w), dtype=np.float32)

        if bbox is not None:
            cx, cy, bw, bh = bbox
            ct_x, ct_y = cx * w, cy * h
            ct_w, ct_h = bw * w, bh * h
            ct_x_int, ct_y_int = int(ct_x), int(ct_y)
            
            if 0 <= ct_x_int < w and 0 <= ct_y_int < h:
                radius = max(0, int(self.gaussian_radius((ct_h, ct_w))))
                self.draw_gaussian(hm[0], (ct_x_int, ct_y_int), radius)
                wh[0, ct_y_int, ct_x_int] = ct_w
                wh[1, ct_y_int, ct_x_int] = ct_h
                offset[0, ct_y_int, ct_x_int] = ct_x - ct_x_int
                offset[1, ct_y_int, ct_x_int] = ct_y - ct_y_int
                mask[0, ct_y_int, ct_x_int] = 1
        
        return torch.from_numpy(hm), torch.from_numpy(wh), torch.from_numpy(offset), torch.from_numpy(mask)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        
        q_img = cv2.imread(item['query_path'])
        if q_img is None:
            return self.__getitem__((idx + 1) % len(self))
        q_img = cv2.cvtColor(q_img, cv2.COLOR_BGR2RGB)
        
        ref_imgs_t = []
        for r_path in item['ref_paths'][:3]:
            r_img = cv2.imread(r_path)
            if r_img is not None:
                r_img = cv2.cvtColor(r_img, cv2.COLOR_BGR2RGB)
                res = self.ref_transform(image=r_img)
                ref_imgs_t.append(res['image'])
        
        while len(ref_imgs_t) < 3:
            if len(ref_imgs_t) > 0:
                ref_imgs_t.append(ref_imgs_t[-1])
            else:
                ref_imgs_t.append(torch.zeros((3, self.img_size, self.img_size)))
        
        ref_imgs_tensor = torch.stack(ref_imgs_t)

        bbox = item['bbox']
        try:
            aug = self.transform(image=q_img, bboxes=[bbox], class_labels=[1])
            q_img_tensor = aug['image']
            if len(aug['bboxes']) > 0:
                target_bbox = aug['bboxes'][0]
            else:
                target_bbox = None
        except:
            q_img_tensor = self.ref_transform(image=q_img)['image']
            target_bbox = bbox

        target = self.generate_target(target_bbox)
        return q_img_tensor, ref_imgs_tensor, target
