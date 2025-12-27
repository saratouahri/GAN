# gan_project/train.py
import argparse
import os
import torch
import yaml
from torch import nn
from tqdm import tqdm

from models.generators import CIFARGenerator, FashionGenerator
from models.discriminators import CIFARDiscriminator, FashionDiscriminator
from utils.data import get_cifar10_loader, get_fashion_mnist_loader
from utils.visualization import generate_noise, one_hot_encode_labels, combine_vectors, show_tensor_images

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=["cifar10", "fashion_mnist"], required=True)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    dataset_config = config[args.dataset]
    common = config["common"]

    # Device
    device = "cuda" if torch.cuda.is_available() and common["device"] != "cpu" else "cpu"

    # Data
    if args.dataset == "cifar10":
        dataloader = get_cifar10_loader(batch_size=dataset_config["batch_size"])
        generator = CIFARGenerator(
            input_dim=dataset_config["latent_dim"] + dataset_config["num_classes"],
            image_channels=3,
            hidden_dim=dataset_config["hidden_dim"]
        ).to(device)
        discriminator = CIFARDiscriminator(
            image_channels=3,
            num_classes=dataset_config["num_classes"],
            hidden_dim=dataset_config["hidden_dim"]
        ).to(device)
        criterion = nn.BCELoss()
        image_size = (3, 32, 32)
    else:
        dataloader = get_fashion_mnist_loader(batch_size=dataset_config["batch_size"])
        generator = FashionGenerator(
            input_dim=dataset_config["latent_dim"] + dataset_config["num_classes"],
            image_channels=1,
            hidden_dim=dataset_config["hidden_dim"]
        ).to(device)
        discriminator = FashionDiscriminator(
            image_channels=1,
            hidden_dim=dataset_config["hidden_dim"]
        ).to(device)
        criterion = nn.BCEWithLogitsLoss()
        image_size = (1, 28, 28)

    # Optimizers
    gen_optimizer = torch.optim.Adam(generator.parameters(), lr=common["learning_rate"], betas=common["betas"])
    disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=common["learning_rate"], betas=common["betas"])

    # Training
    os.makedirs(dataset_config["checkpoint_dir"], exist_ok=True)

    for epoch in range(dataset_config["epochs"]):
        epoch_num = epoch + 1
        pbar = tqdm(dataloader, desc=f"Epoch {epoch_num}/{dataset_config['epochs']}")
        for real, labels in pbar:
            real, labels = real.to(device), labels.to(device)
            cur_batch = real.size(0)

            real_labels = torch.ones(cur_batch, 1, device=device)
            fake_labels = torch.zeros(cur_batch, 1, device=device)

            # One-hot labels
            one_hot = one_hot_encode_labels(labels, dataset_config["num_classes"]).float().to(device)
            img_labels = one_hot[:, :, None, None].repeat(1, 1, image_size[1], image_size[2])

            # Discriminator step
            disc_optimizer.zero_grad()
            real_input = torch.cat([real, img_labels], dim=1)
            real_pred = discriminator(real_input)
            real_loss = criterion(real_pred, real_labels)

            noise = generate_noise(cur_batch, dataset_config["latent_dim"], device)
            noise_labels = combine_vectors(noise, one_hot)
            fake = generator(noise_labels)
            fake_input = torch.cat([fake.detach(), img_labels], dim=1)
            fake_pred = discriminator(fake_input)
            fake_loss = criterion(fake_pred, fake_labels)

            disc_loss = real_loss + fake_loss
            disc_loss.backward()
            disc_optimizer.step()

            # Generator step
            gen_optimizer.zero_grad()
            fake_input = torch.cat([fake, img_labels], dim=1)
            fake_pred = discriminator(fake_input)
            gen_loss = criterion(fake_pred, real_labels)
            gen_loss.backward()
            gen_optimizer.step()

            pbar.set_postfix(D_loss=disc_loss.item(), G_loss=gen_loss.item())

        # Save checkpoint every 10 epochs
        if epoch_num % 10 == 0:
            torch.save(generator.state_dict(), f"{dataset_config['checkpoint_dir']}/generator_epoch_{epoch_num}.pth")
            torch.save(discriminator.state_dict(), f"{dataset_config['checkpoint_dir']}/discriminator_epoch_{epoch_num}.pth")

if __name__ == "__main__":
    main()