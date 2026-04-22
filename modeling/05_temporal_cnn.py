"""
05 — Temporal CNN & CNN-LSTM Hybrid for VOC Prediction
Uses 14-day windowed sequence data. Focal loss, early stopping on val AUC-PR.
"""

import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from config import (
    load_seq_data, load_class_weights,
    find_best_threshold, evaluate_model, print_metrics, save_results, RESULTS_DIR
)

# ── Device ──────────────────────────────────────────────────────────────────
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Device: {device}")

# ── Data ────────────────────────────────────────────────────────────────────
X_train, X_val, X_test, y_train, y_val, y_test = load_seq_data()
cw = load_class_weights()
pos_weight_val = cw['pos_weight']
print(f"Seq shapes — Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

BATCH_SIZE = 2048
N_FEATURES = X_train.shape[2]
SEQ_LEN = X_train.shape[1]

train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
val_ds   = TensorDataset(torch.FloatTensor(X_val),   torch.FloatTensor(y_val))
test_ds  = TensorDataset(torch.FloatTensor(X_test),  torch.FloatTensor(y_test))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)


# ── Focal Loss ──────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0)
        focal = alpha_t * (1 - pt) ** self.gamma * bce
        return focal.mean()


# ── 1D Temporal CNN ─────────────────────────────────────────────────────────
class TemporalCNN(nn.Module):
    """1D CNN operating over the time dimension of sequences."""
    def __init__(self, input_dim, dropout=0.3):
        super().__init__()
        # Input: (batch, seq_len, features) -> transpose to (batch, features, seq_len) for Conv1d
        self.conv_block = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # global average pooling
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = x.permute(0, 2, 1)  # -> (batch, features, seq_len)
        x = self.conv_block(x)
        x = x.squeeze(-1)       # -> (batch, 64)
        return self.fc(x).squeeze(-1)


# ── CNN-LSTM Hybrid ─────────────────────────────────────────────────────────
class CNNLSTMClassifier(nn.Module):
    """CNN extracts local patterns, LSTM captures sequential dependencies."""
    def __init__(self, input_dim, hidden_dim=64, dropout=0.3):
        super().__init__()
        # CNN feature extractor (applied per time step doesn't work well;
        # instead apply 1D conv over time, then feed to LSTM)
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(64, hidden_dim, num_layers=1, batch_first=True, dropout=0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = x.permute(0, 2, 1)      # -> (batch, features, seq_len)
        x = self.cnn(x)              # -> (batch, 64, seq_len)
        x = x.permute(0, 2, 1)      # -> (batch, seq_len, 64) for LSTM
        out, _ = self.lstm(x)
        out = out[:, -1, :]          # last time step
        out = self.dropout(out)
        return self.fc(out).squeeze(-1)


# ── Training loop ───────────────────────────────────────────────────────────
def train_model(model, model_name, n_epochs=80, lr=1e-3, patience=15):
    model = model.to(device)
    criterion = FocalLoss(alpha=pos_weight_val, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    best_val_auprc = 0.0
    epochs_no_improve = 0
    best_state = None

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_probs = []
        val_labels = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                probs = torch.sigmoid(logits).cpu().numpy()
                val_probs.append(probs)
                val_labels.append(yb.numpy())

        val_probs = np.concatenate(val_probs)
        val_labels = np.concatenate(val_labels)
        from sklearn.metrics import average_precision_score
        val_auprc = average_precision_score(val_labels, val_probs)

        scheduler.step(val_auprc)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {total_loss/len(train_loader):.4f} | Val AUC-PR: {val_auprc:.4f}")

        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best val AUC-PR: {best_val_auprc:.4f})")
                break

    model.load_state_dict(best_state)
    model = model.to(device)

    # Test predictions
    model.eval()
    test_probs = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            test_probs.append(probs)
    test_probs = np.concatenate(test_probs)

    # Val probs for threshold tuning
    val_probs_final = []
    with torch.no_grad():
        for xb, _ in val_loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            val_probs_final.append(probs)
    val_probs_final = np.concatenate(val_probs_final)

    best_thr = find_best_threshold(y_val, val_probs_final, metric='f1')
    print(f"  Best threshold (val): {best_thr:.4f}")

    metrics = evaluate_model(y_test, test_probs, threshold=best_thr, model_name=model_name)
    print_metrics(metrics)

    torch.save(best_state, RESULTS_DIR / f"{model_name.lower().replace(' ', '_').replace('-', '_')}_weights.pt")
    save_results(metrics, test_probs, model_name)
    return metrics


# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'#'*60}\n  Training: Temporal 1D CNN\n{'#'*60}")
cnn_model = TemporalCNN(N_FEATURES, dropout=0.3)
cnn_metrics = train_model(cnn_model, "Temporal CNN")

# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'#'*60}\n  Training: CNN-LSTM Hybrid\n{'#'*60}")
cnn_lstm_model = CNNLSTMClassifier(N_FEATURES, hidden_dim=64, dropout=0.3)
cnn_lstm_metrics = train_model(cnn_lstm_model, "CNN-LSTM")


# ═══════════════════════════════════════════════════════════════════════════
#  Summary
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("  TEMPORAL CNN SUMMARY")
print(f"{'='*60}")
for m in [cnn_metrics, cnn_lstm_metrics]:
    print(f"  {m['model']:25s}  AUC-PR={m['auc_pr']:.4f}  F1={m['f1']:.4f}  Sens={m['sensitivity']:.4f}")
print(f"{'='*60}")
print("Done ✓")
