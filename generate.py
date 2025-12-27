# generate.py
import argparse
import os
import torch
import matplotlib.pyplot as plt
import sys

from models.generators import CIFARGenerator, FashionGenerator
from utils.visualization import generate_noise, one_hot_encode_labels, combine_vectors
from torchvision.utils import make_grid

# Class labels for readability
CIFAR10_CLASSES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

FASHION_MNIST_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

def main():
    parser = argparse.ArgumentParser(description="Generate images using a trained conditional GAN.")
    parser.add_argument("--dataset", type=str, choices=["cifar10", "fashion_mnist"], required=True)
    parser.add_argument("--epoch", type=int, required=True, help="Epoch number of saved generator (e.g., 10, 20)")
    parser.add_argument("--class_idx", type=int, required=True, help="Class index to generate (0-9)")
    parser.add_argument("--num_images", type=int, default=25, help="Number of images to generate")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Custom checkpoint directory")
    parser.add_argument("--output", type=str, default=None, help="Save image to file (e.g., output.png)")
    args = parser.parse_args()

    if not (0 <= args.class_idx < 10):
        print("Error: class_idx must be between 0 and 9.")
        sys.exit(1)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set defaults based on dataset
    if args.dataset == "cifar10":
        input_dim = 100 + 10
        image_channels = 3
        image_size = (3, 32, 32)
        checkpoint_dir = args.checkpoint_dir or "./checkpoints/cifar10"
        generator = CIFARGenerator(input_dim=input_dim, image_channels=image_channels).to(device)
        class_names = CIFAR10_CLASSES
    else:
        input_dim = 64 + 10
        image_channels = 1
        image_size = (1, 28, 28)
        checkpoint_dir = args.checkpoint_dir or "./checkpoints/fashion_mnist"
        generator = FashionGenerator(input_dim=input_dim, image_channels=image_channels).to(device)
        class_names = FASHION_MNIST_CLASSES

    # Load checkpoint
    gen_path = os.path.join(checkpoint_dir, f"generator_epoch_{args.epoch}.pth")
    if not os.path.exists(gen_path):
        print(f"Error: Checkpoint not found at {gen_path}")
        sys.exit(1)

    generator.load_state_dict(torch.load(gen_path, map_location=device))
    generator.eval()

    print(f"Generating {args.num_images} images of class '{class_names[args.class_idx]}' ({args.class_idx})...")

    # Generate
    noise = generate_noise(args.num_images, input_dim - 10, device)
    labels = torch.full((args.num_images,), args.class_idx, device=device, dtype=torch.long)
    one_hot = one_hot_encode_labels(labels, 10).to(device)
    noise_and_labels = combine_vectors(noise, one_hot)
    
    with torch.no_grad():
        fake_images = generator(noise_and_labels)

    # Denormalize: [-1, 1] → [0, 1]
    fake_images = (fake_images + 1) / 2

    # Create grid
    nrow = int(args.num_images ** 0.5)
    grid = make_grid(fake_images[:args.num_images], nrow=nrow, padding=2, normalize=False)

    # Plot or save
    plt.figure(figsize=(8, 8))
    if image_channels == 1:
        plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
    else:
        plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.title(f"{args.dataset.upper()} – {class_names[args.class_idx]} (Epoch {args.epoch})")

    if args.output:
        plt.savefig(args.output, bbox_inches='tight', pad_inches=0)
        print(f"Saved image grid to {args.output}")
    else:
        plt.show()

if __name__ == "__main__":
    main()