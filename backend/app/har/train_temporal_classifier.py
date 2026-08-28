import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple, Dict, Any

from app.har.synthetic_generator import SyntheticTrajectoryGenerator, ACTION_LABELS, ACTION_TO_ID, ID_TO_ACTION

class TemporalInteractionClassifier(nn.Module):
    """
    Lightweight 1D-CNN temporal interaction classifier.
    Inference latency: < 1.0 ms on CPU.
    """
    def __init__(self, in_features: int = 16, num_classes: int = 6):
        super().__init__()
        self.conv_net = nn.Sequential(
            # Input: (B, 16, 30)
            nn.Conv1d(in_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2), # (B, 32, 15)

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1) # (B, 64, 1)
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T=30, F=16) -> permute to (B, F=16, T=30)
        x = x.permute(0, 2, 1)
        feat = self.conv_net(x).squeeze(-1)
        logits = self.fc(feat)
        return logits

def train_and_save_model(
    checkpoint_path: str = "./ai/checkpoints/temporal_har.pt",
    epochs: int = 25,
    batch_size: int = 64
) -> Tuple[TemporalInteractionClassifier, float]:
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    print("[Training] Generating synthetic trajectory dataset (3,000 samples across 6 actions)...")
    generator = SyntheticTrajectoryGenerator(seq_len=30)
    X, y = generator.generate_dataset(samples_per_class=600)

    # Train / Validation Split (80 / 20)
    n_train = int(len(X) * 0.8)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TemporalInteractionClassifier(in_features=16, num_classes=len(ACTION_LABELS))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)

    print("[Training] Training lightweight temporal model on CPU...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for bx, by in val_loader:
            out = model(bx)
            preds = out.argmax(dim=-1)
            correct += (preds == by).sum().item()
            total += by.size(0)

    val_acc = correct / max(1, total)
    print(f"[Training] Training complete! Validation Accuracy: {val_acc * 100:.2f}% ({correct}/{total})")

    # Save model and metadata
    torch.save({
        "model_state_dict": model.state_dict(),
        "action_labels": ACTION_LABELS,
        "action_to_id": ACTION_TO_ID,
        "id_to_action": ID_TO_ACTION,
        "val_acc": val_acc,
        "training_data": "SYNTHETIC_FEATURES"
    }, checkpoint_path)
    print(f"[Training] Model checkpoint saved to: {checkpoint_path}")

    return model, val_acc

if __name__ == "__main__":
    train_and_save_model()
