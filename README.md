# PyTorch learning projects

A learning repository documenting the fundamentals of PyTorch: tensors, automatic differentiation, neural networks and image classification.

The example scripts follow the official [PyTorch Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html) and [60 Minute Blitz: Training a Classifier](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html). These are tutorial-based exercises, not original research.

## CIFAR-10 image classifier

The classifier in `src/classifier_training.py` uses a small convolutional neural network (CNN) to classify 32 × 32 colour images from CIFAR-10 into ten categories.

- Convert images to tensors and normalise the pixel values.
- Train on the official training split using cross-entropy loss and stochastic gradient descent (SGD).
- Report mean training loss per epoch.
- Evaluate on the separate test split with gradient tracking disabled, reporting overall and per-class accuracy.
- Save model weights and support evaluating a saved checkpoint.

The model is intentionally simple, with two convolutional layers followed by fully connected layers. The test split is held out from training; if tuning the model in the future, a separate validation split should be used rather than repeatedly tuning against test scores.

## Getting started

From the repository root, with Python 3.10+:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test.py
```

The last command checks the installation and basic tensor operations; it is not an automated test suite. For a GPU-specific or CPU-only build, follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) to install a compatible torch/torchvision pair.

### Train and evaluate

```bash
python src/classifier_training.py --epochs 2 --seed 42
```

CIFAR-10 is downloaded on first use, which requires an internet connection and may take time. Training uses CUDA if available, otherwise CPU. Change `--batch-size`, `--epochs` or `--device cpu` to suit your machine. Datasets and model checkpoints are intentionally excluded from version control.

### Evaluate saved model weights

```bash
python src/classifier_training.py --eval-only --checkpoint cifar_net.pth
```

### Run the automated tests

```bash
python -m unittest discover -s tests
```

Tests use small synthetic tensors instead of CIFAR-10 and cover output shape, parameter updates, and accuracy calculation.

## Learning progress

- Tensors and tensor operations
- Datasets, DataLoaders and transforms
- Autograd and backpropagation
- Building neural networks and training a classifier
- Saving and reloading model weights; evaluating held-out data

The `src/` and `notes/` directories contain learning exercises and notes. The classifier has been extended with evaluation and a command-line interface for easier reproduction. No benchmark results are claimed here until a full run has been recorded. Seeded runs aim for more consistent results, but hardware and library versions can cause variation.

## Next steps

- Record test metrics from a complete run.
- Compare model performance with a simple baseline.
- Explore validation splits and custom datasets.

## References

- [PyTorch Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch 60 Minute Blitz: Training a Classifier](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
