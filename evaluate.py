# evaluate.py
import argparse
import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import numpy as np

from models.generators import CIFARGenerator, FashionGenerator
from utils.visualization import generate_noise, one_hot_encode_labels, combine_vectors
from pytorch_fid.fid_score import calculate_fid_given_paths
import shutil
import tempfile

def save_real_images(dataset_name, num_images, output_dir):
    """Save real test images to a folder for FID."""
    os.makedirs(output_dir, exist_ok=True)
    
    if dataset_name == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        dataset = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    # Use subset if needed
    indices = list(range(min(num_images, len(dataset))))
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=64, shuffle=False)

    to_pil = transforms.ToPILImage()
    denorm = lambda x: (x + 1) / 2  # [-1,1] → [0,1]

    idx = 0
    for images, _ in tqdm(loader, desc="Saving real images"):
        for img in images:
            img_denorm = denorm(img)
            pil_img = to_pil(torch.clamp(img_denorm, 0, 1))
            pil_img.save(os.path.join(output_dir, f"real_{idx:05d}.png"))
            idx += 1
            if idx >= num_images:
                break
        if idx >= num_images:
            break

def save_fake_images(generator, device, dataset_name, num_images, output_dir, latent_dim):
    """Generate and save fake images."""
    os.makedirs(output_dir, exist_ok=True)
    
    to_pil = transforms.ToPILImage()
    denorm = lambda x: (x + 1) / 2

    generated = 0
    batch_size = 64
    with torch.no_grad():
        while generated < num_images:
            cur_batch = min(batch_size, num_images - generated)
            noise = generate_noise(cur_batch, latent_dim, device)
            labels = torch.randint(0, 10, (cur_batch,), device=device)
            one_hot = one_hot_encode_labels(labels, 10).to(device)
            noise_and_labels = combine_vectors(noise, one_hot)
            fake = generator(noise_and_labels)

            for img in fake:
                img_denorm = denorm(img.cpu())
                pil_img = to_pil(torch.clamp(img_denorm, 0, 1))
                pil_img.save(os.path.join(output_dir, f"fake_{generated:05d}.png"))
                generated += 1

def main():
    parser = argparse.ArgumentParser(description="Evaluate GAN using Fréchet Inception Distance (FID).")
    parser.add_argument("--dataset", type=str, choices=["cifar10", "fashion_mnist"], required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--num_images", type=int, default=10000, help="Number of images for FID (min 1000 recommended)")
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths
    if args.dataset == "cifar10":
        latent_dim = 100
        input_dim = 110
        checkpoint_dir = args.checkpoint_dir or "./checkpoints/cifar10"
        generator = CIFARGenerator(input_dim=input_dim, image_channels=3).to(device)
    else:
        latent_dim = 64
        input_dim = 74
        checkpoint_dir = args.checkpoint_dir or "./checkpoints/fashion_mnist"
        generator = FashionGenerator(input_dim=input_dim, image_channels=1).to(device)

    # Load model
    gen_path = os.path.join(checkpoint_dir, f"generator_epoch_{args.epoch}.pth")
    if not os.path.exists(gen_path):
        raise FileNotFoundError(f"Generator checkpoint not found: {gen_path}")
    generator.load_state_dict(torch.load(gen_path, map_location=device))
    generator.eval()

    # Create temporary directories for FID
    with tempfile.TemporaryDirectory() as temp_dir:
        real_dir = os.path.join(temp_dir, "real")
        fake_dir = os.path.join(temp_dir, "fake")

        print("Saving real images...")
        save_real_images(args.dataset, args.num_images, real_dir)

        print("Generating and saving fake images...")
        save_fake_images(generator, device, args.dataset, args.num_images, fake_dir, latent_dim)

        print("Computing FID...")
        fid_value = calculate_fid_given_paths(
            paths=[real_dir, fake_dir],
            batch_size=50,
            device=device,
            dims=2048
        )

    print(f"\n✅ FID Score for {args.dataset} (Epoch {args.epoch}): {fid_value:.2f}")
    print(f"Lower is better. Typical good CIFAR-10 GANs: 20–40; Fashion-MNIST: 10–25.")

if __name__ == "__main__":
    main()