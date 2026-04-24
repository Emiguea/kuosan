import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import argparse

from config import Config
from data_loader import get_dataloader
from unet import UNet, DoubleConv, Down, Up
from ddpm import DDPM, DiffusionProcess


def visualize_unet_structure(config, output_path=None):
    print("\n" + "="*70)
    print("U-Net 网络结构可视化")
    print("="*70)

    device = config.device
    model = UNet(
        in_channels=config.img_channels,
        out_channels=config.img_channels,
        device=device
    ).to(device)

    print("\n网络层级结构:")
    print("-" * 70)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    print("\n详细层结构:")
    print("-" * 70)

    def print_module(module, indent=0, name=""):
        prefix = "  " * indent
        module_name = module.__class__.__name__

        num_params = sum(p.numel() for p in module.parameters())

        if isinstance(module, (DoubleConv, Down, Up)):
            print(f"{prefix}├── {name} ({module_name}): {num_params:,} 参数")
            for n, m in module.named_children():
                if n == 'double_conv':
                    for i, conv in enumerate(m):
                        print_module(conv, indent + 2, f"DoubleConv层{i+1}")
                elif n == 'maxpool_conv':
                    print_module(m, indent + 2, "MaxPool+Conv")
                elif n == 'emb_layer':
                    print_module(m, indent + 2, "时间嵌入层")
                elif n == 'up':
                    print_module(m, indent + 2, "上采样层")
                elif n == 'conv':
                    print_module(m, indent + 2, "卷积层")
        elif isinstance(module, (nn.Conv2d, nn.Linear, nn.GroupNorm, nn.Upsample, nn.MaxPool2d)):
            if isinstance(module, nn.Conv2d):
                in_ch, out_ch = module.in_channels, module.out_channels
                kernel = module.kernel_size[0]
                print(f"{prefix}├── {name}: Conv2d({in_ch}→{out_ch}, kernel={kernel}) - {num_params:,} 参数")
            elif isinstance(module, nn.Linear):
                in_feat, out_feat = module.in_features, module.out_features
                print(f"{prefix}├── {name}: Linear({in_feat}→{out_feat}) - {num_params:,} 参数")
            elif isinstance(module, nn.GroupNorm):
                print(f"{prefix}├── {name}: GroupNorm({module.num_groups}组)")
            else:
                print(f"{prefix}├── {name}: {module_name}")
        else:
            children = list(module.named_children())
            if children:
                print(f"{prefix}├── {name} ({module_name}):")
                for n, m in children:
                    print_module(m, indent + 1, n)
            else:
                print(f"{prefix}├── {name}: {module_name}")

    print_module(model, 0, "UNet")

    print("\n" + "-" * 70)
    print("U-Net 架构说明:")
    print("-" * 70)
    print("1. 输入层 (DoubleConv): 初始特征提取")
    print("2. 下采样路径 (Down x3): 逐步缩小空间尺寸，增加通道数")
    print("   - MaxPool2d: 尺寸减半")
    print("   - DoubleConv: 特征提取（含残差连接）")
    print("   - 时间嵌入层: 将时间步信息注入特征")
    print("3. 瓶颈层 (DoubleConv x3): 最深层特征处理")
    print("4. 上采样路径 (Up x3): 逐步恢复空间尺寸")
    print("   - Upsample: 尺寸加倍")
    print("   - 跳跃连接: 与对应下采样层特征拼接")
    print("   - 时间嵌入层: 将时间步信息注入特征")
    print("5. 输出层 (Conv2d): 1x1卷积生成最终输出")
    print("=" * 70)

    if output_path:
        info = {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "dataset": config.dataset_name,
            "img_channels": config.img_channels,
            "img_size": config.img_size
        }

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('off')

        info_text = f"U-Net 网络结构信息\n\n"
        info_text += f"数据集: {config.dataset_name}\n"
        info_text += f"输入尺寸: {config.img_channels} x {config.img_size} x {config.img_size}\n"
        info_text += f"总参数量: {total_params:,}\n"
        info_text += f"可训练参数量: {trainable_params:,}\n\n"
        info_text += "架构:\n"
        info_text += "  输入: DoubleConv(64)\n"
        info_text += "  下采样: Down(64→128) → Down(128→256) → Down(256→256)\n"
        info_text += "  瓶颈: DoubleConv(256→512) → DoubleConv(512→512) → DoubleConv(512→256)\n"
        info_text += "  上采样: Up(512→128) → Up(256→64) → Up(128→64)\n"
        info_text += f"  输出: Conv2d(64→{config.img_channels})\n"

        ax.text(0.05, 0.95, info_text, transform=ax.transAxes,
                fontsize=12, verticalalignment='top',
                fontfamily='monospace')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n网络结构信息图已保存到: {output_path}")

    return model


def visualize_forward_diffusion(config, num_steps=10, output_path=None):
    print("\n" + "="*70)
    print("前向扩散（加噪）过程可视化")
    print("="*70)

    device = config.device

    print("\n加载数据...")
    dataloader = get_dataloader(config, train=True)
    data_iter = iter(dataloader)
    images, _ = next(data_iter)
    x_0 = images[0:1].to(device)

    print(f"原始图像尺寸: {x_0.shape}")

    diffusion = DiffusionProcess(config)

    print(f"\n扩散参数:")
    print(f"  总时间步数: {config.timesteps}")
    print(f"  Beta起始值: {config.beta_start}")
    print(f"  Beta结束值: {config.beta_end}")

    steps = torch.linspace(0, config.timesteps - 1, num_steps, dtype=torch.long, device=device)

    noisy_images = []
    for t in steps:
        t_tensor = torch.tensor([t], device=device, dtype=torch.long)
        x_noisy, _ = diffusion.forward_diffusion_sample(x_0, t_tensor)
        noisy_images.append(x_noisy)

    images_tensor = torch.cat(noisy_images, dim=0)

    noisy_images_np = []
    for img in images_tensor:
        img = img.detach().cpu()
        img = (img + 1.0) / 2.0
        img = torch.clamp(img, 0.0, 1.0)
        if img.dim() == 3:
            img = img.permute(1, 2, 0).numpy()
        img = (img * 255).astype(np.uint8)
        noisy_images_np.append(img)

    fig, axes = plt.subplots(1, num_steps, figsize=(20, 3))

    for i, (ax, img, step) in enumerate(zip(axes, noisy_images_np, steps.cpu().numpy())):
        if len(img.shape) == 2 or img.shape[2] == 1:
            ax.imshow(img.squeeze(), cmap='gray')
        else:
            ax.imshow(img)
        ax.set_title(f't={step}\n√α̅_t={torch.sqrt(diffusion.alpha_hat[step]).item():.3f}', fontsize=9)
        ax.axis('off')

    plt.suptitle(f'前向扩散过程: 从干净图像到纯噪声 (t=0 → t={config.timesteps-1})', fontsize=14, y=1.02)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n前向扩散过程图已保存到: {output_path}")

    plt.close()

    print("\n" + "-" * 70)
    print("前向扩散过程说明:")
    print("-" * 70)
    print("数学公式: q(x_t | x_0) = N(√α̅_t · x_0, (1-α̅_t) · I)")
    print("")
    print("其中:")
    print("  - β_t: 从0.0001线性增加到0.02")
    print("  - α_t = 1 - β_t")
    print("  - α̅_t = Π_{i=1}^t α_i  (累积乘积)")
    print("")
    print("过程:")
    print("  t=0:     原始干净图像 (√α̅_0≈1, 噪声很小)")
    print("  t增加:   逐步添加高斯噪声，√α̅_t逐渐减小")
    print(f"  t={config.timesteps-1}:  接近纯高斯噪声 (√α̅_t≈0)")
    print("=" * 70)

    return noisy_images_np, steps.cpu().numpy()


def visualize_beta_schedule(config, output_path=None):
    print("\n" + "="*70)
    print("Beta调度可视化")
    print("="*70)

    diffusion = DiffusionProcess(config)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    timesteps = range(config.timesteps)

    axes[0, 0].plot(timesteps, diffusion.beta.cpu().numpy(), 'b-', linewidth=2)
    axes[0, 0].set_xlabel('时间步 t')
    axes[0, 0].set_ylabel('β_t')
    axes[0, 0].set_title('Beta 调度 (β_t)')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(timesteps, diffusion.alpha.cpu().numpy(), 'g-', linewidth=2)
    axes[0, 1].set_xlabel('时间步 t')
    axes[0, 1].set_ylabel('α_t = 1 - β_t')
    axes[0, 1].set_title('Alpha (α_t)')
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(timesteps, diffusion.alpha_hat.cpu().numpy(), 'r-', linewidth=2)
    axes[1, 0].set_xlabel('时间步 t')
    axes[1, 0].set_ylabel('α̅_t = Π α_i')
    axes[1, 0].set_title('累积 Alpha (α̅_t)')
    axes[1, 0].grid(True, alpha=0.3)

    sqrt_alpha_hat = torch.sqrt(diffusion.alpha_hat).cpu().numpy()
    sqrt_one_minus_alpha_hat = torch.sqrt(1 - diffusion.alpha_hat).cpu().numpy()
    axes[1, 1].plot(timesteps, sqrt_alpha_hat, 'b-', linewidth=2, label='√α̅_t (信号)')
    axes[1, 1].plot(timesteps, sqrt_one_minus_alpha_hat, 'r-', linewidth=2, label='√(1-α̅_t) (噪声)')
    axes[1, 1].set_xlabel('时间步 t')
    axes[1, 1].set_ylabel('系数')
    axes[1, 1].set_title('信号与噪声的比例')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('DDPM 扩散过程参数可视化', fontsize=14, y=1.02)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\nBeta调度图已保存到: {output_path}")

    plt.close()

    print("\n" + "-" * 70)
    print("参数说明:")
    print("-" * 70)
    print("1. β_t: 每一步添加的噪声量，从0.0001线性增加到0.02")
    print("2. α_t = 1 - β_t: 保留的信号比例")
    print("3. α̅_t = Π_{i=1}^t α_i: 累积的信号保留比例")
    print("4. x_t = √α̅_t · x_0 + √(1-α̅_t) · ε")
    print("   - √α̅_t: 原始图像的权重（随时间递减）")
    print("   - √(1-α̅_t): 噪声的权重（随时间递增）")
    print("=" * 70)


def parse_args():
    parser = argparse.ArgumentParser(description="完整的可视化演示脚本")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "CIFAR10"])
    parser.add_argument("--output_dir", type=str, default="./visualization_outputs")
    parser.add_argument("--num_steps", type=int, default=10, help="前向扩散可视化的步数")
    parser.add_argument("--show", action="store_true", help="显示图表（需要GUI环境）")
    return parser.parse_args()


def main():
    args = parse_args()

    config = Config(args.dataset)
    device = config.device

    print(f"\n使用设备: {device}")
    print(f"数据集: {config.dataset_name}")

    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "#"*70)
    print("# 开始可视化演示")
    print("#"*70)

    print("\n" + "#"*70)
    print("# 1. U-Net 网络结构可视化")
    print("#"*70)
    unet_output = os.path.join(args.output_dir, "unet_structure.png")
    visualize_unet_structure(config, output_path=unet_output)

    print("\n" + "#"*70)
    print("# 2. Beta 调度可视化")
    print("#"*70)
    beta_output = os.path.join(args.output_dir, "beta_schedule.png")
    visualize_beta_schedule(config, output_path=beta_output)

    print("\n" + "#"*70)
    print("# 3. 前向扩散（加噪）过程可视化")
    print("#"*70)
    diffusion_output = os.path.join(args.output_dir, "forward_diffusion.png")
    visualize_forward_diffusion(config, num_steps=args.num_steps, output_path=diffusion_output)

    print("\n" + "#"*70)
    print("# 可视化演示完成！")
    print("#"*70)
    print(f"\n所有输出已保存到: {args.output_dir}")
    print("生成的文件:")
    print(f"  - unet_structure.png: U-Net网络结构信息")
    print(f"  - beta_schedule.png: Beta调度及相关参数")
    print(f"  - forward_diffusion.png: 前向扩散（加噪）过程")


if __name__ == "__main__":
    main()
