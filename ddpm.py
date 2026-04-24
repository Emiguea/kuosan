import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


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
