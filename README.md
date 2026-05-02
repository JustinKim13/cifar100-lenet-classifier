# CIFAR-100 Image Classifier (LeNet + PyTorch)

A convolutional neural network trained on CIFAR-100 from scratch using PyTorch. Built as part of UW-Madison CS 540 (Intro to AI).

## Architecture

LeNet adapted for 100-class classification on 32x32 RGB images:

```
Conv2d(3, 6, 5) → ReLU → MaxPool2d(2)
Conv2d(6, 16, 5) → ReLU → MaxPool2d(2)
Flatten
Linear(400, 256) → ReLU
Linear(256, 128) → ReLU
Linear(128, 100)
```

## Setup

```bash
pip install torch torchvision tqdm pillow numpy
```

The CIFAR-100 dataset is downloaded automatically on first run.

## Training

```bash
python train_cifar100.py --epochs 10 --lr 0.001 --batch-size 32
```

Resume from a checkpoint:
```bash
python train_cifar100.py --resume ./outputs/checkpoint.pth.tar
```

## Evaluation

```bash
python eval_cifar100.py --load ./outputs/model_best.pth.tar
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 10 | Number of training epochs |
| `--lr` | 0.001 | Learning rate |
| `--batch-size` | 32 | Mini-batch size |
| `--resume` | — | Path to checkpoint to resume from |
| `--load` | `outputs/model_best.pth.tar` | Path to model for evaluation |
