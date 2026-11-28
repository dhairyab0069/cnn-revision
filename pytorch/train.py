"""Train the PyTorch network on the same MNIST subset as ../numpy_cnn/cnn.py.

    python3 pytorch/train.py
"""
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load_mnist
from model import SmallCNN

# 1. DATA (loaded at the top level, so the tests can import val_images and val_labels)
(train_images, train_labels), (val_images, val_labels), _ = load_mnist()   # the test split is ignored on purpose
train_images = torch.tensor(train_images, dtype=torch.float32).permute(0, 3, 1, 2)   # (N, 28, 28, 1) -> (N, 1, 28, 28)
train_labels = torch.tensor(train_labels, dtype=torch.long)
val_images = torch.tensor(val_images, dtype=torch.float32).permute(0, 3, 1, 2)
val_labels = torch.tensor(val_labels, dtype=torch.long)


# 2. EVALUATE
def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return loss.item(), accuracy


# 3. SET UP
def setup(seed=0, lr=0.02, epochs=10, batch_size=32):
    torch.manual_seed(seed)
    model = SmallCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    return model, optimizer, epochs, batch_size


# 4. THE LOOP (only when the file is run directly, not when it is imported)
if __name__ == "__main__":
    print("Training images shape:", train_images.shape)        # (1000, 1, 28, 28)
    print("Training labels shape:", train_labels.shape)        # (1000,)
    print("Validation images shape:", val_images.shape)        # (200, 1, 28, 28)
    print("Validation labels shape:", val_labels.shape)        # (200,)

    model, optimizer, epochs, batch_size = setup()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_images))
        total_loss = 0.0
        for i in range(0, len(train_images), batch_size):
            batch_indices = order[i:i + batch_size]
            batch_images = train_images[batch_indices]
            batch_labels = train_labels[batch_indices]

            optimizer.zero_grad()
            logits = model(batch_images)
            loss = F.cross_entropy(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_indices)

        val_loss, val_accuracy = evaluate(model, val_images, val_labels)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {total_loss / len(train_images):.4f} - Val Loss: {val_loss:.4f} - Val Accuracy: {val_accuracy:.4f}")
