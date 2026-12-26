"""Train and evaluate a tutorial-based CNN on CIFAR-10."""
import argparse
from pathlib import Path
import random

import torch
from torch import nn
import torch.nn.functional as F
from torch import optim


CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # Raw logits for CrossEntropyLoss.


def train_epoch(model, loader, criterion, optimizer, device):
    """Return mean training loss, weighted by the number of examples."""
    model.train()
    total_loss, total = 0.0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
    if total == 0:
        raise ValueError("Training loader is empty")
    return total_loss / total


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate held-out predictions; count correct and total for each class."""
    model.eval()
    correct = torch.zeros(len(CLASSES), dtype=torch.long)
    totals = torch.zeros_like(correct)
    for inputs, labels in loader:
        predictions = model(inputs.to(device)).argmax(dim=1).cpu()
        labels = labels.cpu()
        totals += torch.bincount(labels, minlength=len(CLASSES))
        correct += torch.bincount(labels[predictions == labels], minlength=len(CLASSES))
    total = int(totals.sum())
    if total == 0:
        raise ValueError("Evaluation loader is empty")
    return int(correct.sum()) / total, correct, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", default="cifar_net.pth")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--eval-only", action="store_true", help="Load checkpoint and evaluate without training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")

    # Seed initial parameters and shuffling. GPU hardware and library versions
    # can still introduce variation, so this is not a bitwise guarantee.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(device_name)

    # Import here so the test suite does not need torchvision or dataset files.
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test_data = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    model = Network().to(device)
    checkpoint = Path(args.checkpoint)
    if args.eval_only:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    else:
        train_data = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transform)
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = torch.utils.data.DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True, generator=generator
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        for epoch in range(args.epochs):
            loss = train_epoch(model, train_loader, criterion, optimizer, device)
            print(f"Epoch {epoch + 1}/{args.epochs}: training loss = {loss:.4f}")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
        print(f"Saved model weights to {checkpoint}")

    accuracy, correct, totals = evaluate(model, test_loader, device)
    print(f"Held-out test accuracy: {accuracy:.2%} ({int(correct.sum())}/{int(totals.sum())})")
    for label, hits, count in zip(CLASSES, correct.tolist(), totals.tolist()):
        value = f"{hits / count:.2%}" if count else "N/A"
        print(f"{label:>5}: {value} ({hits}/{count})")


if __name__ == "__main__":
    main()
