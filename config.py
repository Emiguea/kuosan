import torch


class Config:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_name = "MNIST"
    img_channels = 1
    img_size = 32
    num_classes = 10

    timesteps = 1000
    beta_start = 0.0001
    beta_end = 0.02

    batch_size = 128
    epochs = 50
    learning_rate = 2e-4

    num_samples = 16
    save_interval = 5

    def __init__(self, dataset_name=None):
        if dataset_name:
            self.dataset_name = dataset_name
            if dataset_name == "MNIST":
                self.img_channels = 1
                self.img_size = 32
            elif dataset_name == "CIFAR10":
                self.img_channels = 3
                self.img_size = 32
