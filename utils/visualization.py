import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

def generate_noise(batch_size, noise_dim, device='cpu'):
    return torch.randn(batch_size, noise_dim, device=device)

def one_hot_encode_labels(labels, num_classes):
    return torch.nn.functional.one_hot(labels, num_classes)

def combine_vectors(x, y):
    return torch.cat((x.float(), y.float()), dim=1)

def show_tensor_images(image_tensor, num_images=25, size=None, nrow=5, show=True):
    image_tensor = (image_tensor + 1) / 2  # Denormalize [-1,1] → [0,1]
    image_unflat = image_tensor.detach().cpu()
    image_grid = make_grid(image_unflat[:num_images], nrow=nrow)
    if size and size[0] == 1:  # grayscale
        plt.imshow(image_grid.permute(1, 2, 0).squeeze(), cmap="gray")
    else:
        plt.imshow(image_grid.permute(1, 2, 0).squeeze())
    if show:
        plt.show()