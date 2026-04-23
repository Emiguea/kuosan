import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from PIL import Image
import argparse
import glob


def tensor_to_image(tensor, dataset_name="MNIST"):
    tensor = tensor.detach().cpu()

    if dataset_name == "MNIST":
        tensor = (tensor + 1.0) / 2.0
    elif dataset_name == "CIFAR10":
        tensor = (tensor + 1.0) / 2.0

    tensor = torch.clamp(tensor, 0.0, 1.0)

    if tensor.dim() == 4:
        tensor = tensor.permute(0, 2, 3, 1).numpy()
    elif tensor.dim() == 3:
        tensor = tensor.permute(1, 2, 0).numpy()

    tensor = (tensor * 255).astype(np.uint8)
    return tensor


def create_image_grid(images, nrow=4, dataset_name="MNIST"):
    if isinstance(images, torch.Tensor):
        images = tensor_to_image(images, dataset_name)

    batch_size = images.shape[0]
    ncol = (batch_size + nrow - 1) // nrow

    img_h, img_w = images.shape[1], images.shape[2]
    channels = images.shape[3] if len(images.shape) > 3 else 1

    grid_img = np.zeros((nrow * img_h, ncol * img_w, channels), dtype=np.uint8)

    for idx, img in enumerate(images):
        row = idx // ncol
        col = idx % ncol
        grid_img[row*img_h:(row+1)*img_h, col*img_w:(col+1)*img_w] = img

    if channels == 1:
        grid_img = grid_img.squeeze(-1)

    return grid_img


def save_generated_images(images, output_path, nrow=4, dataset_name="MNIST"):
    grid_img = create_image_grid(images, nrow=nrow, dataset_name=dataset_name)

    if len(grid_img.shape) == 2 or grid_img.shape[2] == 1:
        im = Image.fromarray(grid_img.squeeze(), "L")
    else:
        im = Image.fromarray(grid_img)

    im.save(output_path)
    print(f"Image saved to {output_path}")
    return grid_img


def create_diffusion_animation(step_files_dir, output_path, nrow=4, dataset_name="MNIST", interval=100):
    step_files = sorted(glob.glob(os.path.join(step_files_dir, "step_*.pt")))

    if not step_files:
        raise ValueError(f"No step files found in {step_files_dir}")

    print(f"Found {len(step_files)} steps for animation")

    frames = []

    for step_file in step_files:
        images = torch.load(step_file, map_location="cpu")
        grid_img = create_image_grid(images, nrow=nrow, dataset_name=dataset_name)
        frames.append(grid_img)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.axis("off")

    if len(frames[0].shape) == 2 or frames[0].shape[2] == 1:
        im = ax.imshow(frames[0].squeeze(), cmap="gray", animated=True)
    else:
        im = ax.imshow(frames[0], animated=True)

    def update(frame):
        if len(frame.shape) == 2 or frame.shape[2] == 1:
            im.set_array(frame.squeeze())
        else:
            im.set_array(frame)
        return [im]

    ani = animation.FuncAnimation(
        fig, update, frames=frames, interval=interval, blit=True, repeat=True
    )

    if output_path.endswith(".gif"):
        ani.save(output_path, writer="pillow", fps=10)
    elif output_path.endswith(".mp4"):
        ani.save(output_path, writer="ffmpeg", fps=10)

    print(f"Animation saved to {output_path}")
    plt.close(fig)

    return ani


def visualize_forward_diffusion_example(x_0, diffusion_process, num_steps=10, dataset_name="MNIST"):
    device = x_0.device

    steps = torch.linspace(0, diffusion_process.timesteps - 1, num_steps, dtype=torch.long, device=device)

    images = [x_0[0:1].clone()]

    for t in steps[1:]:
        t_tensor = torch.tensor([t], device=device, dtype=torch.long)
        x_noisy, _ = diffusion_process.forward_diffusion_sample(x_0[0:1], t_tensor)
        images.append(x_noisy)

    images_tensor = torch.cat(images, dim=0)
    grid_img = create_image_grid(images_tensor, nrow=1, dataset_name=dataset_name)

    return grid_img, steps.cpu().numpy()


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize generated images and create animations")
    parser.add_argument("--images", type=str, help="Path to generated images .pt file")
    parser.add_argument("--intermediate_dir", type=str, help="Directory containing intermediate step files")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "CIFAR10"])
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--nrow", type=int, default=4)
    parser.add_argument("--animation_format", type=str, default="gif", choices=["gif", "mp4"])
    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.images:
        images = torch.load(args.images, map_location="cpu")
        output_path = os.path.join(args.output_dir, "generated_grid.png")
        save_generated_images(images, output_path, nrow=args.nrow, dataset_name=args.dataset)

    if args.intermediate_dir:
        output_path = os.path.join(args.output_dir, f"diffusion_animation.{args.animation_format}")
        create_diffusion_animation(
            args.intermediate_dir,
            output_path,
            nrow=args.nrow,
            dataset_name=args.dataset
        )


if __name__ == "__main__":
    main()
