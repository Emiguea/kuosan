import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from scipy import linalg
import argparse
import json

from config import Config
from data_loader import get_dataloader
from unet import UNet
from ddpm import DDPM


class InceptionV3FeatureExtractor(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        self.device = device

        try:
            from torchvision.models import inception_v3, Inception_V3_Weights
            self.inception = inception_v3(weights=Inception_V3_Weights.DEFAULT).to(device)
            self.inception.fc = nn.Identity()
            self.inception.eval()
            self.available = True
        except:
            self.available = False
            print("Warning: InceptionV3 not available. Using simplified CNN for features.")
            self._build_simplified_cnn()

    def _build_simplified_cnn(self):
        self.simple_cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        ).to(self.device)
        self.available = True

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)

        if hasattr(self, "inception"):
            with torch.no_grad():
                x = self.inception(x)
        else:
            with torch.no_grad():
                x = self.simple_cnn(x)

        return x


def calculate_activation_statistics(images, model, batch_size=32, device="cuda"):
    if isinstance(images, torch.Tensor):
        images = images.to(device)

        features = []
        num_batches = (len(images) + batch_size - 1) // batch_size

        for i in range(num_batches):
            batch = images[i*batch_size:(i+1)*batch_size]
            feat = model(batch).cpu().numpy()
            features.append(feat)

        features = np.concatenate(features, axis=0)
    else:
        dataloader = images
        features = []

        for batch, _ in dataloader:
            batch = batch.to(device)
            feat = model(batch).cpu().numpy()
            features.append(feat)

        features = np.concatenate(features, axis=0)

    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)

    return mu, sigma


def calculate_fid(mu1, sigma1, mu2, sigma2):
    diff = mu1 - mu2

    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)

    return fid


def calculate_inception_score(images, model, batch_size=32, device="cuda", num_splits=10):
    if isinstance(images, torch.Tensor):
        images = images.to(device)
        features = []
        num_batches = (len(images) + batch_size - 1) // batch_size

        for i in range(num_batches):
            batch = images[i*batch_size:(i+1)*batch_size]
            feat = model(batch).cpu().numpy()
            features.append(feat)

        features = np.concatenate(features, axis=0)
    else:
        features = []
        for batch, _ in images:
            batch = batch.to(device)
            feat = model(batch).cpu().numpy()
            features.append(feat)
        features = np.concatenate(features, axis=0)

    features = np.exp(features) / np.sum(np.exp(features), axis=1, keepdims=True)

    scores = []
    for i in range(num_splits):
        part = features[(i * len(features) // num_splits):((i + 1) * len(features) // num_splits)]
        kl = part * (np.log(part) - np.log(np.expand_dims(np.mean(part, 0), 0)))
        kl = np.mean(np.sum(kl, 1))
        scores.append(np.exp(kl))

    return np.mean(scores), np.std(scores)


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

    return ddpm


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated images using FID and IS")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "CIFAR10"])
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint (optional if using pre-generated images)")
    parser.add_argument("--generated_images", type=str, help="Path to pre-generated images .pt file")
    parser.add_argument("--num_samples", type=int, default=1000, help="Number of samples to generate/evaluate")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    return parser.parse_args()


def main():
    args = parse_args()

    config = Config(args.dataset)
    device = config.device

    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading InceptionV3 feature extractor...")
    feature_extractor = InceptionV3FeatureExtractor(device=device)

    print("Calculating statistics for real images...")
    real_dataloader = get_dataloader(config, train=True)
    mu_real, sigma_real = calculate_activation_statistics(
        real_dataloader,
        feature_extractor,
        batch_size=args.batch_size,
        device=device
    )

    if args.generated_images:
        print(f"Loading pre-generated images from {args.generated_images}...")
        generated_images = torch.load(args.generated_images, map_location=device)
    elif args.checkpoint:
        print(f"Generating {args.num_samples} images from model...")
        ddpm = load_model(args.checkpoint, config)

        generated_images = []
        with torch.no_grad():
            for i in range(0, args.num_samples, config.num_samples):
                batch_size = min(config.num_samples, args.num_samples - i)
                batch = ddpm.sample(batch_size)
                generated_images.append(batch)

        generated_images = torch.cat(generated_images, dim=0)

        torch.save(generated_images, os.path.join(args.output_dir, "eval_generated_images.pt"))
    else:
        raise ValueError("Must provide either --checkpoint or --generated_images")

    print("Calculating statistics for generated images...")
    mu_gen, sigma_gen = calculate_activation_statistics(
        generated_images,
        feature_extractor,
        batch_size=args.batch_size,
        device=device
    )

    print("Calculating FID score...")
    fid_score = calculate_fid(mu_real, sigma_real, mu_gen, sigma_gen)

    print("Calculating Inception Score...")
    try:
        is_mean, is_std = calculate_inception_score(
            generated_images,
            feature_extractor,
            batch_size=args.batch_size,
            device=device
        )
    except:
        is_mean, is_std = 0, 0
        print("Warning: Inception Score calculation skipped.")

    results = {
        "dataset": args.dataset,
        "num_samples": args.num_samples,
        "fid": float(fid_score),
        "inception_score_mean": float(is_mean),
        "inception_score_std": float(is_std),
    }

    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    print(f"FID Score: {fid_score:.4f}")
    if is_mean > 0:
        print(f"Inception Score: {is_mean:.4f} +/- {is_std:.4f}")
    print("="*50)

    results_path = os.path.join(args.output_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {results_path}")

    return results


if __name__ == "__main__":
    main()
