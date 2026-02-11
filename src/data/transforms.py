from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms():
    # Minimal, anatomy-preserving augmentations
    return A.Compose(
        [
            A.ShiftScaleRotate(
                shift_limit=0.02,
                scale_limit=0.05,
                rotate_limit=7,
                border_mode=0,
                value=0,
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.05,
                contrast_limit=0.05,
                p=0.3,
            ),
            ToTensorV2(),
        ]
    )


def get_eval_transforms():
    return A.Compose([ToTensorV2()])
