import os
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

def get_dataloaders(data_dir, batch_size=16):
    train_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor()
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    train_dir = os.path.join(data_dir, 'Training')
    test_dir = os.path.join(data_dir, 'Testing')

    if os.path.exists(train_dir) and os.path.exists(test_dir):
        full_train_dataset = ImageFolder(train_dir, transform=train_transform)
        test_ds = ImageFolder(test_dir, transform=val_transform)
        
        train_size = int(0.85 * len(full_train_dataset))
        val_size = len(full_train_dataset) - train_size
        
        train_ds, val_ds = torch.utils.data.random_split(
            full_train_dataset, [train_size, val_size]
        )
        classes = full_train_dataset.classes
    else:
        dataset = ImageFolder(data_dir, transform=train_transform)
        
        train_size = int(0.7 * len(dataset))
        val_size = int(0.15 * len(dataset))
        test_size = len(dataset) - train_size - val_size

        train_ds, val_ds, test_ds = torch.utils.data.random_split(
            dataset, [train_size, val_size, test_size]
        )
        classes = dataset.classes

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size),
        DataLoader(test_ds, batch_size=batch_size),
        classes
    )
