import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from config import Config


def get_dataloader(config: Config, train: bool = True):
    transform_list = [
        transforms.Resize((config.img_size, config.img_size)),
        transforms.ToTensor(),
    ]

    if config.dataset_name == "MNIST":
        transform_list.append(transforms.Normalize((0.5,), (0.5,)))
    elif config.dataset_name == "CIFAR10":
        transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))

    transform = transforms.Compose(transform_list)

    if config.dataset_name == "MNIST":
        dataset = datasets.MNIST(
            root="./data",
            train=train,
            download=True,
            transform=transform
        )
    elif config.dataset_name == "CIFAR10":
        dataset = datasets.CIFAR10(
            root="./data",
            train=train,
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {config.dataset_name}")

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=train,
        num_workers=0,
        drop_last=train
    )

    return dataloader
