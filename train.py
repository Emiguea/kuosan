import os
import torch
import torch.nn as nn
from torch.optim import Adam
import argparse

from config import Config
from data_loader import get_dataloader
from unet import UNet
from ddpm import DDPM


def parse_args():
    parser = argparse.ArgumentParser(description="Train DDPM on MNIST or CIFAR-10")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "CIFAR10"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--load_checkpoint", type=str, default=None)
    return parser.parse_args()


def save_checkpoint(model, optimizer, epoch, loss, path):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer, path):
    checkpoint = torch.load(path, map_location=lambda storage, loc: storage)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    print(f"Checkpoint loaded from {path} (epoch {epoch})")
    return epoch, loss


def train():
    args = parse_args()

    config = Config(args.dataset)
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr
    config.timesteps = args.timesteps

    device = config.device
    print(f"Using device: {device}")
    print(f"Dataset: {config.dataset_name}")
    print(f"Image size: {config.img_size}x{config.img_size}x{config.img_channels}")

    dataloader = get_dataloader(config, train=True)

    unet = UNet(
        in_channels=config.img_channels,
        out_channels=config.img_channels,
        device=device
    ).to(device)

    ddpm = DDPM(unet, config).to(device)

    optimizer = Adam(ddpm.parameters(), lr=config.learning_rate)
    loss_mse = nn.MSELoss()

    start_epoch = 0
    if args.load_checkpoint and os.path.exists(args.load_checkpoint):
        start_epoch, _ = load_checkpoint(ddpm, optimizer, args.load_checkpoint)
        start_epoch += 1

    os.makedirs(args.save_dir, exist_ok=True)

    print("Starting training...")
    for epoch in range(start_epoch, config.epochs):
        ddpm.train()
        epoch_loss = 0.0
        num_batches = 0

        for batch_idx, (images, _) in enumerate(dataloader):
            images = images.to(device)

            t = torch.randint(0, config.timesteps, (images.shape[0],), device=device).long()

            optimizer.zero_grad()

            noise_pred, noise = ddpm(images, t)
            loss = loss_mse(noise_pred, noise)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

            if batch_idx % 100 == 0:
                print(f"Epoch [{epoch+1}/{config.epochs}] Batch [{batch_idx}/{len(dataloader)}] Loss: {loss.item():.4f}")

        avg_loss = epoch_loss / num_batches
        print(f"Epoch [{epoch+1}/{config.epochs}] Average Loss: {avg_loss:.4f}")

        if (epoch + 1) % config.save_interval == 0 or epoch == config.epochs - 1:
            checkpoint_path = os.path.join(args.save_dir, f"{config.dataset_name}_epoch_{epoch+1}.pt")
            save_checkpoint(ddpm, optimizer, epoch, avg_loss, checkpoint_path)

    print("Training completed!")


if __name__ == "__main__":
    train()
