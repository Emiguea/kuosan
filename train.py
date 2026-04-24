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
    parser.add_argument("--preview_interval", type=int, default=1,
                        help="Preview generated images every N epochs (0 to disable)")
    parser.add_argument("--preview_samples", type=int, default=8,
                        help="Number of preview images to generate")
    parser.add_argument("--preview_seed", type=int, default=42,
                        help="Random seed for consistent preview noise")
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


def save_preview_images(images, output_path, nrow=4, dataset_name="MNIST"):
    """保存预览图像为网格图
    Args:
        images: torch.Tensor [B, C, H, W]
        output_path: 输出路径
        nrow: 每行显示的图像数
        dataset_name: 数据集名称
    """
    try:
        from visualization import create_image_grid
        from PIL import Image
        import numpy as np

        grid_img = create_image_grid(images, nrow=nrow, dataset_name=dataset_name)

        if len(grid_img.shape) == 2 or grid_img.shape[2] == 1:
            im = Image.fromarray(grid_img.squeeze(), "L")
        else:
            im = Image.fromarray(grid_img)

        im.save(output_path)
        print(f"Preview saved to: {output_path}")
    except ImportError:
        torch.save(images, output_path.replace(".png", ".pt"))
        print(f"Preview tensor saved to: {output_path.replace('.png', '.pt')}")


def generate_fixed_noise(config, num_samples, seed=42):
    """生成固定种子的噪声，用于训练过程中的一致预览
    Args:
        config: 配置对象
        num_samples: 噪声数量
        seed: 随机种子
    Returns:
        固定噪声张量 [num_samples, C, H, W]
    """
    generator = torch.Generator(device=config.device)
    generator.manual_seed(seed)

    noise = torch.randn(
        (num_samples, config.img_channels, config.img_size, config.img_size),
        device=config.device,
        generator=generator
    )
    return noise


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

    preview_dir = os.path.join(args.save_dir, "previews")
    fixed_preview_noise = None

    if args.preview_interval > 0:
        os.makedirs(preview_dir, exist_ok=True)
        print(f"Generating fixed preview noise with seed {args.preview_seed}...")
        fixed_preview_noise = generate_fixed_noise(
            config, args.preview_samples, seed=args.preview_seed
        )
        print(f"Preview will be saved every {args.preview_interval} epochs")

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

        if args.preview_interval > 0 and (epoch + 1) % args.preview_interval == 0:
            print(f"\nGenerating preview images for epoch {epoch+1}...")
            ddpm.eval()
            with torch.no_grad():
                preview_images = ddpm.sample_from_noise(fixed_preview_noise, save_intermediate=False)

            preview_path = os.path.join(preview_dir, f"epoch_{epoch+1:04d}.png")
            save_preview_images(
                preview_images,
                preview_path,
                nrow=min(4, args.preview_samples),
                dataset_name=config.dataset_name
            )

            if (epoch + 1) % max(1, args.preview_interval * 5) == 0:
                torch.save(preview_images, os.path.join(preview_dir, f"epoch_{epoch+1:04d}.pt"))

            ddpm.train()

        if (epoch + 1) % config.save_interval == 0 or epoch == config.epochs - 1:
            checkpoint_path = os.path.join(args.save_dir, f"{config.dataset_name}_epoch_{epoch+1}.pt")
            save_checkpoint(ddpm, optimizer, epoch, avg_loss, checkpoint_path)

    print("Training completed!")

    if args.preview_interval > 0:
        print(f"\nPreview images saved in: {preview_dir}")
        print("You can create an animation of the training progress from these previews.")


if __name__ == "__main__":
    train()
