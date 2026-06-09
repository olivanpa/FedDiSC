"""
Dataset and DataLoader utilities
"""
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import SimpleITK as sitk
import numpy as np
import os


def to_onehot(mask, num_classes=8):
    """Convert label mask to one-hot encoding"""
    mask_onehot = torch.zeros(num_classes, *mask.shape)
    for i in range(num_classes):
        mask_onehot[i, mask == i] = 1
    return mask_onehot


class SegmentationDataset(Dataset):
    """Dataset for 3D medical image segmentation"""

    def __init__(self, df, cfg, transform=None, mode='train'):
        self.df = df
        self.cfg = cfg
        self.transform = transform
        self.mode = mode
        self.folder = cfg.folder

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        case_dict = self.df.iloc[index]
        folder_path = os.path.join(self.cfg.data_dir, self.folder, case_dict['name'])

        # Load image
        img_sitk = sitk.ReadImage(os.path.join(folder_path, 'image.nii.gz'))
        img = torch.tensor(sitk.GetArrayFromImage(img_sitk))

        # Load mask
        mask_sitk = sitk.ReadImage(os.path.join(folder_path, 'label.nii.gz'))
        mask = to_onehot(torch.tensor(sitk.GetArrayFromImage(mask_sitk).astype(np.float32)))

        data = {'image': img[None, :], 'mask': mask}

        if self.transform:
            data = self.transform(data)

        return {
            'image': data['image'],
            'mask': data['mask'],
            'case': case_dict['name']
        }


def get_train_dataloader(dataset, cfg):
    """Create distributed training dataloader"""
    sampler = DistributedSampler(
        dataset,
        num_replicas=cfg.world_size,
        rank=cfg.local_rank
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=4,
        sampler=sampler,
        pin_memory=True
    )


def get_val_dataloader(dataset, cfg):
    """Create distributed validation dataloader"""
    sampler = DistributedSampler(
        dataset,
        num_replicas=cfg.world_size,
        rank=cfg.local_rank
    )
    return DataLoader(
        dataset,
        batch_size=cfg.val_batch_size,
        num_workers=4,
        sampler=sampler
    )
