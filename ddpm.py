import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


def slerp(z1, z2, t):
    """球面线性插值 (Spherical Linear Interpolation)
    适用于高维空间中的平滑插值，比线性插值更适合噪声向量
    """
    z1_norm = z1 / torch.norm(z1, dim=list(range(1, z1.dim())), keepdim=True)
    z2_norm = z2 / torch.norm(z2, dim=list(range(1, z2.dim())), keepdim=True)

    dot = torch.sum(z1_norm * z2_norm, dim=list(range(1, z1.dim())), keepdim=True)
    dot = torch.clamp(dot, -1.0, 1.0)

    theta = torch.acos(dot)

    sin_theta = torch.sin(theta)

    if torch.allclose(sin_theta, torch.zeros_like(sin_theta)):
        return (1 - t) * z1 + t * z2

    z_out = (torch.sin((1 - t) * theta) / sin_theta) * z1 + (torch.sin(t * theta) / sin_theta) * z2
    return z_out


def lerp(z1, z2, t):
    """线性插值 (Linear Interpolation)"""
    return (1 - t) * z1 + t * z2


def interpolate_noise(z1, z2, num_interpolations, method='slerp'):
    """在两个噪声向量之间生成插值点

    Args:
        z1: 起始噪声 [B, C, H, W]
        z2: 目标噪声 [B, C, H, W]
        num_interpolations: 插值点数量（包含端点）
        method: 'slerp' 或 'lerp'

    Returns:
        插值后的噪声序列 [num_interpolations, B, C, H, W] 或 [num_interpolations, C, H, W]
    """
    is_single = z1.dim() == 3
    if is_single:
        z1 = z1.unsqueeze(0)
        z2 = z2.unsqueeze(0)

    interpolations = []
    for i in range(num_interpolations):
        t = i / (num_interpolations - 1)
        if method == 'slerp':
            z_interp = slerp(z1, z2, t)
        else:
            z_interp = lerp(z1, z2, t)
        interpolations.append(z_interp)

    result = torch.cat(interpolations, dim=0)

    if is_single and result.size(1) == 1:
        result = result.squeeze(1)

    return result


class DiffusionProcess:
    def __init__(self, config: Config):
        self.config = config
        self.device = config.device
        self.timesteps = config.timesteps

        self.beta = self._linear_beta_schedule()
        self.alpha = 1.0 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def _linear_beta_schedule(self):
        return torch.linspace(
            self.config.beta_start,
            self.config.beta_end,
            self.timesteps,
            device=self.device
        )

    def _cosine_beta_schedule(self, s=0.008):
        steps = self.timesteps + 1
        x = torch.linspace(0, self.timesteps, steps, device=self.device)
        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def get_index_from_list(self, vals, t, x_shape):
        batch_size = t.shape[0]
        out = vals.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

    def forward_diffusion_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha_hat = torch.sqrt(self.get_index_from_list(self.alpha_hat, t, x_0.shape))
        sqrt_one_minus_alpha_hat = torch.sqrt(self.get_index_from_list(1.0 - self.alpha_hat, t, x_0.shape))

        return sqrt_alpha_hat * x_0 + sqrt_one_minus_alpha_hat * noise, noise


class DDPM(nn.Module):
    def __init__(self, model: nn.Module, config: Config):
        super().__init__()
        self.model = model
        self.config = config
        self.device = config.device
        self.diffusion = DiffusionProcess(config)

    def forward(self, x_0, t):
        x_noisy, noise = self.diffusion.forward_diffusion_sample(x_0, t)
        noise_pred = self.model(x_noisy, t)
        return noise_pred, noise

    @torch.no_grad()
    def sample_timestep(self, x, t):
        betas_t = self.diffusion.get_index_from_list(self.diffusion.beta, t, x.shape)
        sqrt_one_minus_alphas_t = self.diffusion.get_index_from_list(
            torch.sqrt(1.0 - self.diffusion.alpha_hat), t, x.shape
        )
        sqrt_recip_alphas_t = self.diffusion.get_index_from_list(
            torch.sqrt(1.0 / self.diffusion.alpha), t, x.shape
        )

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * self.model(x, t) / sqrt_one_minus_alphas_t
        )

        posterior_variance_t = self.diffusion.get_index_from_list(
            self.diffusion.beta * (1.0 - self.diffusion.alpha_hat.roll(1, 0)) / (1.0 - self.diffusion.alpha_hat),
            t,
            x.shape,
        )

        if t == 0:
            return model_mean
        else:
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, n_samples, save_intermediate=False):
        x = torch.randn(
            (n_samples, self.config.img_channels, self.config.img_size, self.config.img_size),
            device=self.device
        )

        intermediate = []

        for i in range(0, self.config.timesteps)[::-1]:
            t = torch.full((n_samples,), i, device=self.device, dtype=torch.long)
            x = self.sample_timestep(x, t)

            if save_intermediate and (i % 50 == 0 or i == self.config.timesteps - 1 or i == 0):
                intermediate.append(x.clone())

        if save_intermediate:
            return x, intermediate
        return x

    @torch.no_grad()
    def sample_with_steps(self, n_samples, steps_to_save=None):
        if steps_to_save is None:
            steps_to_save = list(range(0, self.config.timesteps, 50)) + [self.config.timesteps - 1]
            steps_to_save = sorted(list(set(steps_to_save)))

        x = torch.randn(
            (n_samples, self.config.img_channels, self.config.img_size, self.config.img_size),
            device=self.device
        )

        images_by_step = {}

        for i in range(0, self.config.timesteps)[::-1]:
            t = torch.full((n_samples,), i, device=self.device, dtype=torch.long)
            x = self.sample_timestep(x, t)

            if i in steps_to_save:
                images_by_step[i] = x.clone()

        if 0 not in images_by_step:
            images_by_step[0] = x.clone()

        sorted_steps = sorted(images_by_step.keys(), reverse=True)
        return {step: images_by_step[step] for step in sorted_steps}

    @torch.no_grad()
    def sample_from_noise(self, x_noise, save_intermediate=False, return_intermediate_steps=None):
        """从给定的噪声开始进行扩散采样

        Args:
            x_noise: 输入噪声 [B, C, H, W]
            save_intermediate: 是否保存中间步骤
            return_intermediate_steps: 指定要保存的时间步列表

        Returns:
            生成的图像，以及可选的中间步骤
        """
        n_samples = x_noise.shape[0]
        x = x_noise.clone()

        if return_intermediate_steps is None and save_intermediate:
            return_intermediate_steps = list(range(0, self.config.timesteps, 50)) + [0, self.config.timesteps - 1]

        intermediate = {}

        for i in range(0, self.config.timesteps)[::-1]:
            t = torch.full((n_samples,), i, device=self.device, dtype=torch.long)
            x = self.sample_timestep(x, t)

            if return_intermediate_steps is not None and i in return_intermediate_steps:
                intermediate[i] = x.clone()

        if return_intermediate_steps is not None:
            if 0 not in intermediate:
                intermediate[0] = x.clone()
            return x, intermediate

        return x

    @torch.no_grad()
    def sample_batch_optimized(self, total_samples, batch_size=None, save_intermediate=False,
                                output_path=None, max_gpu_batch=8, clear_cuda_cache=True):
        """优化的批量生成 - 一次生成多张图，GPU并行处理，优化内存管理

        注意: 对于大量图像生成，建议设置 output_path 进行渐进式保存，避免内存溢出

        Args:
            total_samples: 总共要生成的图像数量
            batch_size: 每批处理的数量（逻辑批次）
            save_intermediate: 是否保存中间步骤（仅对第一批次有效）
            output_path: 如果提供，将分批保存到磁盘，而不是全部保存在内存中
            max_gpu_batch: GPU上实际并行处理的最大数量（根据GPU显存调整）
            clear_cuda_cache: 每批处理后是否清理CUDA缓存

        Returns:
            如果 output_path 为 None: 返回所有生成的图像张量 [total_samples, C, H, W]
            如果 output_path 不为 None: 返回保存的文件路径列表
        """
        import os

        if batch_size is None:
            batch_size = min(16, total_samples)

        max_gpu_batch = min(max_gpu_batch, batch_size)

        num_batches = (total_samples + batch_size - 1) // batch_size

        print(f"\n批量生成配置:")
        print(f"  总样本数: {total_samples}")
        print(f"  逻辑批次大小: {batch_size}")
        print(f"  GPU并行数量: {max_gpu_batch}")
        print(f"  总批次数: {num_batches}")
        if output_path:
            print(f"  输出路径: {output_path} (渐进式保存)")
        else:
            print(f"  输出模式: 内存返回 (对于大量样本可能导致内存溢出)")

        all_samples_cpu = []
        saved_paths = []
        intermediate = None

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            current_batch_size = min(batch_size, total_samples - start_idx)

            print(f"\n处理批次 [{batch_idx + 1}/{num_batches}]")
            print(f"  范围: {start_idx} - {min(start_idx + current_batch_size, total_samples) - 1}")
            print(f"  大小: {current_batch_size}")

            try:
                if batch_idx == 0 and save_intermediate:
                    samples, inter = self._sample_large_batch(
                        current_batch_size, max_gpu_batch, save_intermediate=True
                    )
                    intermediate = inter
                else:
                    samples = self._sample_large_batch(
                        current_batch_size, max_gpu_batch, save_intermediate=False
                    )

                if output_path:
                    base, ext = os.path.splitext(output_path)
                    batch_output = f"{base}_batch_{batch_idx:04d}{ext}"
                    torch.save(samples.cpu(), batch_output)
                    saved_paths.append(batch_output)
                    print(f"  批次已保存到: {batch_output}")
                else:
                    all_samples_cpu.append(samples.cpu())
                    print(f"  批次已添加到内存列表 (当前内存累积: {len(all_samples_cpu)} 批)")

                del samples
                if clear_cuda_cache and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    print(f"  CUDA缓存已清理")

            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "CUDA" in str(e):
                    print(f"\n警告: GPU内存不足!")
                    print(f"错误: {e}")
                    print(f"建议: 减小 max_gpu_batch 参数 (当前: {max_gpu_batch})")

                    if max_gpu_batch > 1:
                        new_max_batch = max(1, max_gpu_batch // 2)
                        print(f"尝试用更小的批次重试: {new_max_batch}")

                        if batch_idx == 0 and save_intermediate:
                            samples, inter = self._sample_large_batch(
                                current_batch_size, new_max_batch, save_intermediate=True
                            )
                            intermediate = inter
                        else:
                            samples = self._sample_large_batch(
                                current_batch_size, new_max_batch, save_intermediate=False
                            )

                        if output_path:
                            base, ext = os.path.splitext(output_path)
                            batch_output = f"{base}_batch_{batch_idx:04d}{ext}"
                            torch.save(samples.cpu(), batch_output)
                            saved_paths.append(batch_output)
                        else:
                            all_samples_cpu.append(samples.cpu())

                        del samples
                        if clear_cuda_cache and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        raise RuntimeError(f"即使 batch_size=1 也内存不足。请检查GPU显存。错误: {e}")
                else:
                    raise

            if (batch_idx + 1) % max(1, num_batches // 10) == 0 or batch_idx == num_batches - 1:
                total_generated = min((batch_idx + 1) * batch_size, total_samples)
                print(f"\n进度: [{total_generated}/{total_samples}] 图像已生成")

        if output_path:
            if save_intermediate and intermediate is not None:
                inter_path = f"{base}_intermediate.pt"
                torch.save(intermediate, inter_path)
                print(f"\n中间步骤已保存到: {inter_path}")
                saved_paths.append(inter_path)
            return saved_paths

        if all_samples_cpu:
            print(f"\n合并 {len(all_samples_cpu)} 个批次...")
            all_samples = torch.cat(all_samples_cpu, dim=0)
            print(f"合并完成，最终形状: {all_samples.shape}")

            if save_intermediate and intermediate is not None:
                return all_samples, intermediate
            return all_samples

        return None

    @torch.no_grad()
    def _sample_large_batch(self, n_samples, max_parallel, save_intermediate=False):
        """内部方法: 分小批次处理大量样本，避免GPU内存溢出

        Args:
            n_samples: 总样本数
            max_parallel: GPU上最大并行数
            save_intermediate: 是否保存中间步骤（仅第一批）

        Returns:
            生成的样本 [n_samples, C, H, W]
        """
        if n_samples <= max_parallel:
            if save_intermediate:
                return self.sample(n_samples, save_intermediate=True)
            else:
                return self.sample(n_samples, save_intermediate=False)

        num_sub_batches = (n_samples + max_parallel - 1) // max_parallel
        all_sub_samples = []
        intermediate = None

        for sub_idx in range(num_sub_batches):
            sub_start = sub_idx * max_parallel
            sub_size = min(max_parallel, n_samples - sub_start)

            if sub_idx == 0 and save_intermediate:
                sub_samples, inter = self.sample(sub_size, save_intermediate=True)
                intermediate = inter
            else:
                sub_samples = self.sample(sub_size, save_intermediate=False)

            all_sub_samples.append(sub_samples.cpu())

            del sub_samples
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if num_sub_batches > 5:
                if (sub_idx + 1) % max(1, num_sub_batches // 5) == 0:
                    print(f"  子批次进度: [{sub_idx + 1}/{num_sub_batches}]")

        all_samples = torch.cat(all_sub_samples, dim=0)

        if save_intermediate and intermediate is not None:
            return all_samples, intermediate
        return all_samples

    @torch.no_grad()
    def sample_interpolated(self, z1=None, z2=None, num_interpolations=10, method='slerp',
                            batch_process=True, return_intermediate=False):
        """插值生成 - 在两个噪声点之间插值，观察渐变过程

        Args:
            z1: 起始噪声 [C, H, W] 或 [1, C, H, W]，如果为None则随机生成
            z2: 目标噪声 [C, H, W] 或 [1, C, H, W]，如果为None则随机生成
            num_interpolations: 插值点数量（包含两个端点）
            method: 插值方法 'slerp' (球面线性插值) 或 'lerp' (线性插值)
            batch_process: 是否批量处理所有插值点（GPU并行）
            return_intermediate: 是否返回扩散过程的中间步骤

        Returns:
            dict: 包含:
                - 'interpolated_images': 插值生成的图像 [num_interpolations, C, H, W]
                - 'z1': 起始噪声
                - 'z2': 目标噪声
                - 'interpolated_noise': 插值后的噪声序列
                - 'diffusion_steps': 可选，扩散中间步骤
        """
        if z1 is None:
            z1 = torch.randn(
                (1, self.config.img_channels, self.config.img_size, self.config.img_size),
                device=self.device
            )
        if z2 is None:
            z2 = torch.randn(
                (1, self.config.img_channels, self.config.img_size, self.config.img_size),
                device=self.device
            )

        if z1.dim() == 3:
            z1 = z1.unsqueeze(0)
        if z2.dim() == 3:
            z2 = z2.unsqueeze(0)

        z1 = z1.to(self.device)
        z2 = z2.to(self.device)

        print(f"Generating {num_interpolations} interpolations using {method}...")

        interpolated_noise = interpolate_noise(z1, z2, num_interpolations, method=method)

        if batch_process:
            if return_intermediate:
                images, diffusion_steps = self.sample_from_noise(
                    interpolated_noise,
                    return_intermediate_steps=list(range(0, self.config.timesteps, 100)) + [0]
                )
                return {
                    'interpolated_images': images,
                    'z1': z1,
                    'z2': z2,
                    'interpolated_noise': interpolated_noise,
                    'diffusion_steps': diffusion_steps
                }
            else:
                images = self.sample_from_noise(interpolated_noise, save_intermediate=False)
                return {
                    'interpolated_images': images,
                    'z1': z1,
                    'z2': z2,
                    'interpolated_noise': interpolated_noise
                }
        else:
            all_images = []
            for i in range(num_interpolations):
                z = interpolated_noise[i:i+1]
                img = self.sample_from_noise(z, save_intermediate=False)
                all_images.append(img)
                if (i + 1) % 5 == 0:
                    print(f"Processed {i + 1}/{num_interpolations} interpolations")

            all_images = torch.cat(all_images, dim=0)
            return {
                'interpolated_images': all_images,
                'z1': z1,
                'z2': z2,
                'interpolated_noise': interpolated_noise
            }
