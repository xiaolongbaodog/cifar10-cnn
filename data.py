"""CIFAR-10 数据准备：预处理、数据集加载与训练/验证集划分。

main.py（VGG-19）和 pretrained_resnet18.py（预训练 ResNet18）共用。
"""
import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2610)

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


def load_datasets(root='./data'):
    """加载三份 CIFAR-10：训练集(带增强)、训练集(不增强，用于验证)、测试集。"""
    trainset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform_train)
    trainset_no_aug = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform_test)
    testset = torchvision.datasets.CIFAR10(
        root=root, train=False, download=True, transform=transform_test)
    return trainset, trainset_no_aug, testset


def split_train_val(trainset, trainset_no_aug, val_ratio=0.1, seed=2026):
    """按固定随机种子划出 val_ratio 比例的验证集，保证各实验划分一致。"""
    num_train = len(trainset)
    indices = list(range(num_train))
    np.random.seed(seed)
    np.random.shuffle(indices)
    split = int(np.floor(val_ratio * num_train))
    train_idx, val_idx = indices[split:], indices[:split]
    train_dataset = Subset(trainset, train_idx)
    val_dataset = Subset(trainset_no_aug, val_idx)
    return train_dataset, val_dataset


def make_loader(dataset, shuffle, batch_size=128, num_workers=2):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)
