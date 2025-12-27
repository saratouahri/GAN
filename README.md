# Conditional Generative Adversarial Networks (cGANs) for Image Synthesis

This project implements **Conditional Generative Adversarial Networks (cGANs)** from scratch in **PyTorch** for two benchmark datasets: **CIFAR-10** and **Fashion-MNIST**. The models are trained to generate class-conditional, synthetic images that resemble real data distributions.

The implementation emphasizes **code modularity, reproducibility, and extensibility**—designed as a clean foundation for research experimentation or educational use.

---

## Key Features

- **Pure PyTorch implementation** — no pretrained models or high-level wrappers.
- **Conditional image generation** — generate images by specifying class labels (e.g., "cat", "sneaker").
- **Modular architecture** — separated models, data loaders, and utilities for maintainability.
- **CLI tools** — train, generate, and evaluate via simple command-line interface.
- **Checkpointing** — models saved every 10 epochs for inspection and reuse.
- **Quantitative evaluation ready** — supports Fréchet Inception Distance (FID) for objective quality assessment.
- **Dockerizable** — reproducible environment via `Dockerfile`.

---

## Project Structure
gan_project/
├── models/ # Generator & Discriminator architectures
│ ├── generators.py
│ └── discriminators.py
├── utils/ # Data loading & visualization
│ ├── data.py
│ └── visualization.py
├── config/ # Hyperparameter configuration
│ └── config.yaml
├── train.py # Training script
├── generate.py # Image generation script
├── evaluate.py # FID-based evaluation
├── Dockerfile
├── requirements.txt
└── README.md


---

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
### 2 . Train a model
# Train on CIFAR-10 (50 epochs by default)
```bash
python train.py --dataset cifar10
```
# Train on Fashion-MNIST
```bash
python train.py --dataset fashion_mnist
```
Checkpoints are saved in ./checkpoints/{dataset}/.
### 3. Generate images
```bash
# Generate 25 "cat" images (class 3) from CIFAR-10 model (epoch 50)
python generate.py --dataset cifar10 --epoch 50 --class_idx 3 --output cats.png

# Generate "sneakers" (class 7) from Fashion-MNIST
python generate.py --dataset fashion_mnist --epoch 50 --class_idx 7 --output sneakers.png
```
### 4. Evaluate with FID (optional)
```bash
pip install pytorch-fid

# Compute FID score (lower = better)
python evaluate.py --dataset cifar10 --epoch 50 --num_images 5000

```

### 5. Results (After 50 Epochs)
## CIFAR-10 — Class 3 (Cat)
![Generated Cats from CIFAR-10](cats.png)
## Fashion-MNIST — Class 7 (Sneaker)
![Fashion-MNIST Sneakers](sneakers.png)
# Note: Images show coherent global structure but lack fine details and sharpness. This is expected given:

The complexity of CIFAR-10 (32×32 RGB, diverse object categories),
Use of a standard DCGAN architecture (no advanced stabilization techniques),
Limited training duration (50 epochs vs. 200+ in reference implementations).
Despite this, the model demonstrates successful adversarial convergence and valid class-conditioning—confirming correctness of implementation.