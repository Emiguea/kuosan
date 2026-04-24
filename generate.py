import os
import torch
import argparse

from config import Config
from unet import UNet
from ddpm import DDPM


def parse_args():
    parser = argparse.ArgumentParser(description="Generate images using trained DDPM")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "CIFAR10"])
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--num_samples", type=int, default=16, help="Number of images to generate")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--save_intermediate", action="store_true", help="Save intermediate steps for animation")
    return parser.parse_args()


def load_model(checkpoint_path, config):
    device = config.device

    unet = UNet(
        in_channels=config.img_channels,
        out_channels=config.img_channels,
        device=device
    ).to(device)

    ddpm = DDPM(unet, config).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    ddpm.load_state_dict(checkpoint["model_state_dict"])
    ddpm.eval()

    print(f"Model loaded from {checkpoint_path}")
    return ddpm


def generate():
    args = parse_args()

    config = Config(args.dataset)
    config.num_samples = args.num_samples

    device = config.device
    print(f"Using device: {device}")

    ddpm = load_model(args.checkpoint, config)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Generating {args.num_samples} images...")

    if args.save_intermediate:
        steps_to_save = list(range(0, config.timesteps, 20)) + [0]
        steps_to_save = sorted(list(set(steps_to_save)), reverse=True)

        with torch.no_grad():
            images_by_step = ddpm.sample_with_steps(args.num_samples, steps_to_save)

        intermediate_dir = os.path.join(args.output_dir, "intermediate")
        os.makedirs(intermediate_dir, exist_ok=True)

        for step, images in images_by_step.items():
            torch.save(images, os.path.join(intermediate_dir, f"step_{step:04d}.pt"))
            print(f"Saved step {step}")

        final_images = images_by_step[0]
    else:
        with torch.no_grad():
            final_images = ddpm.sample(args.num_samples)

    output_path = os.path.join(args.output_dir, "generated_images.pt")
    torch.save(final_images, output_path)
    print(f"Generated images saved to {output_path}")

    return final_images


if __name__ == "__main__":
    generate()
