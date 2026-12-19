"""Training and evaluation loops.

The structure (train_step / eval_step / train) follows the going_modular engine of
Daniel Bourke's Zero to Mastery PyTorch course (MIT licence; see THIRD_PARTY_NOTICES.md).
Changes: loss and accuracy are averaged per sample rather than per batch (with batches of
3 and a last batch of 1 or 2, a per-batch mean over-weights the last batch), and the
training loop takes no test data, so the test set cannot steer training.
"""

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_step(model: nn.Module, dataloader: DataLoader, loss_fn: nn.Module,
               optimizer: torch.optim.Optimizer, device: torch.device) -> tuple[float, float]:
    """Train for one epoch. Returns (mean loss per sample, accuracy)."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = loss_fn(logits, y)  # mean over the batch
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += len(y)
    return total_loss / seen, correct / seen


def eval_step(model: nn.Module, dataloader: DataLoader, loss_fn: nn.Module,
              device: torch.device) -> tuple[float, float]:
    """Evaluate without updating the model. Returns (mean loss per sample, accuracy)."""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            total_loss += loss_fn(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            seen += len(y)
    return total_loss / seen, correct / seen


def train(model: nn.Module, train_dataloader: DataLoader, optimizer: torch.optim.Optimizer,
          loss_fn: nn.Module, epochs: int, device: torch.device,
          verbose: bool = True) -> dict[str, list[float]]:
    """Train for a fixed number of epochs. Returns per-epoch training loss and accuracy.

    There is deliberately no early stopping and no evaluation on held-out data here:
    the number of epochs is fixed in advance, and held-out data are only touched once,
    after training (see train.py and cross_validate.py).
    """
    history: dict[str, list[float]] = {"train_loss": [], "train_acc": []}
    for epoch in range(1, epochs + 1):
        loss, acc = train_step(model, train_dataloader, loss_fn, optimizer, device)
        history["train_loss"].append(loss)
        history["train_acc"].append(acc)
        if verbose:
            print(f"Epoch {epoch:3d} | train_loss {loss:.4f} | train_acc {acc:.4f}")
    return history


def predict_proba(model: nn.Module, dataloader: DataLoader,
                  device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Class probabilities and true labels for every sample, in dataloader order."""
    model.eval()
    probs, labels = [], []
    with torch.inference_mode():
        for X, y in dataloader:
            probs.append(torch.softmax(model(X.to(device)), dim=1).cpu())
            labels.append(y)
    return torch.cat(probs), torch.cat(labels)
