"""Small CPU tests; no CIFAR-10 download required."""
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.classifier_training import Network, evaluate, train_epoch


class FixedModel(nn.Module):
    def forward(self, inputs):
        return inputs


class ClassifierTests(unittest.TestCase):
    def test_network_output_shape(self):
        model = Network()
        self.assertEqual(tuple(model(torch.zeros(3, 3, 32, 32)).shape), (3, 10))

    def test_accuracy_and_per_class_counts(self):
        logits = torch.zeros(3, 10)
        logits[0, 0] = 1
        logits[1, 1] = 1
        logits[2, 2] = 1
        labels = torch.tensor([0, 0, 2])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        model = FixedModel()
        accuracy, correct, totals = evaluate(model, loader, torch.device("cpu"))
        self.assertAlmostEqual(accuracy, 2 / 3)
        self.assertEqual(correct[:3].tolist(), [1, 0, 1])
        self.assertEqual(totals[:3].tolist(), [2, 0, 1])
        self.assertFalse(model.training)

    def test_train_epoch_updates_parameters(self):
        torch.manual_seed(0)
        model = Network()
        loader = DataLoader(TensorDataset(torch.randn(2, 3, 32, 32), torch.tensor([0, 1])), batch_size=2)
        before = model.fc3.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = train_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"))
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(before, model.fc3.weight))


if __name__ == "__main__":
    unittest.main()
