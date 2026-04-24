import os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from PIL import Image
import argparse
import glob
import numpy as np

from config import Config
from unet import UNet
from ddpm import DDPM, interpolate_noise, slerp, lerp
from visualization import create_image_grid, tensor_to_image


def load_trained_model(checkpoint_path, config):
    """加载训练好的模型"""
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

    print(f"Model loaded from: {checkpoint_path}")
    return ddpm


def create_training_progress_animation(preview_dir, output_path, fps=2):
    """从训练预览图像创建训练过程动画

    Args:
        preview_dir: 包含 epoch_XXXX.png 的目录
        output_path: 输出动画路径 (.gif 或 .mp4)
        fps: 帧率
    """
    preview_files = sorted(glob.glob(os.path.join(preview_dir, "epoch_*.png")))

    if not preview_files:
        print(f"No preview images found in {preview_dir}")
        return None

    print(f"Found {len(preview_files)} preview images")

    images = []
    for f in preview_files:
        img = Image.open(f).convert('RGB')
        images.append(np.array(img))

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.axis('off')

    im = ax.imshow(images[0], animated=True)

    def update(frame):
        im.set_array(frame)
        return [im]

    ani = animation.FuncAnimation(
        fig, update, frames=images, interval=1000/fps, blit=True, repeat=True
    )

    if output_path.endswith('.gif'):
        ani.save(output_path, writer='pillow', fps=fps)
    elif output_path.endswith('.mp4'):
        ani.save(output_path, writer='ffmpeg', fps=fps)

    plt.close(fig)
    print(f"Training progress animation saved to: {output_path}")
    return ani


def demo_interpolation(ddpm, config, output_dir, num_interpolations=10, method='slerp'):
    """演示插值生成功能

    Args:
        ddpm: DDPM模型
        config: 配置
        output_dir: 输出目录
        num_interpolations: 插值点数量
        method: 'slerp' 或 'lerp'
    """
    print(f"\n{'='*70}")
    print(f"插值生成演示 - {method.upper()}")
    print(f"{'='*70}")

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n生成 {num_interpolations} 个插值点...")

    result = ddpm.sample_interpolated(
        z1=None,
        z2=None,
        num_interpolations=num_interpolations,
        method=method,
        batch_process=True,
        return_intermediate=False
    )

    interpolated_images = result['interpolated_images']
    z1 = result['z1']
    z2 = result['z2']

    print(f"插值图像 shape: {interpolated_images.shape}")

    grid_img = create_image_grid(interpolated_images, nrow=num_interpolations, dataset_name=config.dataset_name)

    if len(grid_img.shape) == 2 or grid_img.shape[2] == 1:
        im = Image.fromarray(grid_img.squeeze(), "L")
    else:
        im = Image.fromarray(grid_img)

    output_path = os.path.join(output_dir, f"interpolation_{method}.png")
    im.save(output_path)
    print(f"插值网格图已保存到: {output_path}")

    plt.figure(figsize=(12, 8))
    for i in range(num_interpolations):
        plt.subplot(2, (num_interpolations + 1) // 2, i + 1)
        img_np = tensor_to_image(interpolated_images[i:i+1], config.dataset_name)[0]
        if len(img_np.shape) == 2 or img_np.shape[2] == 1:
            plt.imshow(img_np.squeeze(), cmap='gray')
        else:
            plt.imshow(img_np)
        plt.title(f't={i/(num_interpolations-1):.2f}')
        plt.axis('off')

    plt.suptitle(f'{method.upper()} 插值: 从图像A到图像B的渐变', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"interpolation_{method}_detailed.png"), dpi=150)
    plt.close()

    print("\n" + "-" * 70)
    print("插值方法说明:")
    print("-" * 70)
    print(f"1. SLERP (球面线性插值):")
    print("   - 适合高维空间中的平滑插值")
    print("   - 在单位超球面上进行插值")
    print("   - 公式: z_out = sin((1-t)θ)/sinθ * z1 + sin(tθ)/sinθ * z2")
    print("   - 其中 θ = arccos(z1·z2)")
    print("")
    print(f"2. LERP (线性插值):")
    print("   - 简单的线性插值")
    print("   - 公式: z_out = (1-t) * z1 + t * z2")
    print("   - 在欧几里得空间中进行线性插值")
    print("=" * 70)

    return interpolated_images, z1, z2


def demo_batch_generation(ddpm, config, output_dir, total_samples=100, batch_size=16, max_gpu_batch=4):
    """演示批量生成优化

    Args:
        ddpm: DDPM模型
        config: 配置
        output_dir: 输出目录
        total_samples: 总生成数量
        batch_size: 逻辑批次数
        max_gpu_batch: GPU上实际并行处理的最大数量（根据GPU显存调整）
    """
    print(f"\n{'='*70}")
    print("批量生成优化演示")
    print(f"{'='*70}")

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n配置:")
    print(f"  总样本数: {total_samples}")
    print(f"  逻辑批次大小: {batch_size}")
    print(f"  GPU并行数量: {max_gpu_batch}")

    use_disk_saving = total_samples > 200

    if use_disk_saving:
        print(f"  保存模式: 渐进式保存到磁盘 (避免内存溢出)")
    else:
        print(f"  保存模式: 内存返回")

    import time
    start_time = time.time()

    try:
        if use_disk_saving:
            output_path = os.path.join(output_dir, f"batch_{total_samples}.pt")
            print(f"\n开始批量生成，结果将保存到: {output_path}")

            saved_paths = ddpm.sample_batch_optimized(
                total_samples=total_samples,
                batch_size=batch_size,
                max_gpu_batch=max_gpu_batch,
                save_intermediate=True,
                output_path=output_path,
                clear_cuda_cache=True
            )

            print(f"\n已保存 {len(saved_paths)} 个文件:")
            for path in saved_paths[:5]:
                print(f"  - {path}")
            if len(saved_paths) > 5:
                print(f"  - ... 还有 {len(saved_paths) - 5} 个文件")

            all_samples = None
            intermediate = None

        else:
            print(f"\n开始批量生成，结果将返回内存...")

            result = ddpm.sample_batch_optimized(
                total_samples=total_samples,
                batch_size=batch_size,
                max_gpu_batch=max_gpu_batch,
                save_intermediate=True,
                clear_cuda_cache=True
            )

            if isinstance(result, tuple):
                all_samples, intermediate = result
            else:
                all_samples = result
                intermediate = None

    except RuntimeError as e:
        print(f"\n错误: {e}")
        print(f"\n建议:")
        print(f"  1. 减小 max_gpu_batch 参数 (当前: {max_gpu_batch})")
        print(f"  2. 如果生成大量样本(>200)，设置 output_path 进行渐进式保存")
        print(f"  3. 检查GPU显存是否足够")
        raise

    elapsed = time.time() - start_time

    if all_samples is not None:
        print(f"\n生成完成!")
        print(f"总数量: {len(all_samples)} 张")
        print(f"耗时: {elapsed:.2f} 秒")
        print(f"平均速度: {len(all_samples)/elapsed:.2f} 张/秒")

        torch.save(all_samples, os.path.join(output_dir, f"batch_{total_samples}_samples.pt"))
        print(f"\n批量样本已保存到: {os.path.join(output_dir, f'batch_{total_samples}_samples.pt')}")

        n_preview = min(16, total_samples)
        preview_indices = torch.randperm(total_samples)[:n_preview]
        preview_images = all_samples[preview_indices]

        grid_img = create_image_grid(preview_images, nrow=4, dataset_name=config.dataset_name)

        if len(grid_img.shape) == 2 or grid_img.shape[2] == 1:
            im = Image.fromarray(grid_img.squeeze(), "L")
        else:
            im = Image.fromarray(grid_img)

        preview_path = os.path.join(output_dir, "batch_preview.png")
        im.save(preview_path)
        print(f"预览图已保存到: {preview_path}")
    else:
        print(f"\n生成完成!")
        print(f"总数量: {total_samples} 张")
        print(f"耗时: {elapsed:.2f} 秒")
        print(f"平均速度: {total_samples/elapsed:.2f} 张/秒")
        print(f"\n注意: 样本已渐进式保存到磁盘，请检查 {output_dir}")

    print("\n" + "-" * 70)
    print("批量生成优化说明:")
    print("-" * 70)
    print("1. 双层分批策略:")
    print("   - 逻辑批次 (batch_size): 较大批次，用于进度管理")
    print("   - GPU并行 (max_gpu_batch): 实际在GPU上并行的数量")
    print("   - 对于小显存GPU，建议 max_gpu_batch=2 或 4")
    print("")
    print("2. 内存管理:")
    print("   - 每批处理后将结果移到CPU")
    print("   - 清理CUDA缓存 (torch.cuda.empty_cache())")
    print("   - 大量样本时建议渐进式保存到磁盘")
    print("")
    print("3. 错误恢复:")
    print("   - 检测到GPU内存不足时自动减小批次重试")
    print("   - 提供明确的错误信息和建议")
    print("")
    print("4. 使用建议:")
    print("   - 少量样本 (<200): 直接内存返回")
    print("   - 大量样本 (>200): 使用 output_path 渐进式保存")
    print("   - 小显存GPU: 设置 max_gpu_batch=2 或 4")
    print("=" * 70)

    return all_samples


def demo_preview_animation(preview_dir, output_dir):
    """演示训练预览动画生成"""
    print(f"\n{'='*70}")
    print("训练过程预览动画演示")
    print(f"{'='*70}")

    os.makedirs(output_dir, exist_ok=True)

    preview_files = sorted(glob.glob(os.path.join(preview_dir, "epoch_*.png")))

    if not preview_files:
        print(f"警告: 在 {preview_dir} 中未找到预览图像")
        print("请先运行带有 --preview_interval 参数的训练")
        return None

    print(f"找到 {len(preview_files)} 个训练预览")

    output_path = os.path.join(output_dir, "training_progress.gif")
    create_training_progress_animation(preview_dir, output_path, fps=2)

    print("\n" + "-" * 70)
    print("实时预览功能说明:")
    print("-" * 70)
    print("1. 固定噪声种子:")
    print("   - 使用相同的随机种子生成固定噪声")
    print("   - 确保每轮生成相同的起始点")
    print("")
    print("2. 定期生成:")
    print("   - 每 N 个 epoch 生成一次预览")
    print("   - 使用 --preview_interval 参数设置")
    print("")
    print("3. 训练过程可视化:")
    print("   - 通过动画观察生成质量随训练的提升")
    print("   - 可以看到图像从模糊到清晰的过程")
    print("=" * 70)


def parse_args():
    parser = argparse.ArgumentParser(description="高级功能演示脚本")
    parser.add_argument("--checkpoint", type=str, required=True, help="训练好的模型检查点路径")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "CIFAR10"])
    parser.add_argument("--output_dir", type=str, default="./advanced_demo")

    parser.add_argument("--interpolation", action="store_true", help="运行插值生成演示")
    parser.add_argument("--num_interpolations", type=int, default=10, help="插值点数量")
    parser.add_argument("--interp_method", type=str, default="both", choices=["slerp", "lerp", "both"])

    parser.add_argument("--batch_gen", action="store_true", help="运行批量生成演示")
    parser.add_argument("--total_samples", type=int, default=100, help="批量生成总数")
    parser.add_argument("--batch_size", type=int, default=32, help="每批大小")

    parser.add_argument("--preview_dir", type=str, default=None, help="训练预览目录（用于生成动画）")

    parser.add_argument("--all", action="store_true", help="运行所有演示")

    return parser.parse_args()


def main():
    args = parse_args()

    config = Config(args.dataset)
    device = config.device

    print(f"\n{'#'*70}")
    print("# DDPM 高级功能演示")
    print(f"{'#'*70}")
    print(f"\n设备: {device}")
    print(f"数据集: {config.dataset_name}")
    print(f"检查点: {args.checkpoint}")

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n加载模型...")
    ddpm = load_trained_model(args.checkpoint, config)

    run_all = args.all

    if run_all or args.interpolation:
        methods = []
        if args.interp_method == "both":
            methods = ["slerp", "lerp"]
        else:
            methods = [args.interp_method]

        for method in methods:
            demo_interpolation(
                ddpm, config,
                output_dir=os.path.join(args.output_dir, "interpolation"),
                num_interpolations=args.num_interpolations,
                method=method
            )

    if run_all or args.batch_gen:
        demo_batch_generation(
            ddpm, config,
            output_dir=os.path.join(args.output_dir, "batch_generation"),
            total_samples=args.total_samples,
            batch_size=args.batch_size
        )

    if args.preview_dir:
        demo_preview_animation(
            args.preview_dir,
            output_dir=os.path.join(args.output_dir, "training_animation")
        )

    print(f"\n{'#'*70}")
    print("# 演示完成!")
    print(f"{'#'*70}")
    print(f"\n所有输出已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()
