"""Train / eval transforms. Bit-identical to the v1 core block (cell 6)."""
import torch
import torchvision.transforms as T

from .config import IMAGENET_MEAN, IMAGENET_STD


def build_transforms(img_size):
    train_transform = T.Compose([
        T.Resize(img_size),
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_resize = int(img_size * 256 / 224)
    test_transform = T.Compose([
        T.Resize(eval_resize), T.CenterCrop(img_size),
        T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    raw_test_transform = T.Compose([T.Resize(eval_resize), T.CenterCrop(img_size), T.ToTensor()])
    return train_transform, test_transform, raw_test_transform


def normalize_batch(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std
