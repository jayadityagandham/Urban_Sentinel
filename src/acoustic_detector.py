"""
Urban Sentinel - Acoustic Pipeline Leak Detection Engine
1D DenseNet architecture for time-series acoustic/vibration signal classification.

Detects underground water & drainage pipeline faults from acoustic emission
and accelerometer vibration sensor data.

Architecture:
    Input → 1D Conv → [DenseBlock × 3] → Global Avg Pool → FC → Sigmoid
    Each DenseBlock has growth_rate=16, 4 layers with skip connections.
"""

import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split


# ─────────────────────────── 1D DenseNet Architecture ───────────────────────────

class _DenseLayer1D(nn.Module):
    """Single dense layer: BN → ReLU → Conv1D(1×1 bottleneck) → BN → ReLU → Conv1D(3)."""
    def __init__(self, in_channels: int, growth_rate: int, bn_size: int = 4, drop_rate: float = 0.2):
        super().__init__()
        mid = bn_size * growth_rate
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.conv1 = nn.Conv1d(in_channels, mid, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(mid)
        self.conv2 = nn.Conv1d(mid, growth_rate, kernel_size=3, padding=1, bias=False)
        self.drop_rate = drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        return torch.cat([x, out], dim=1)


class _DenseBlock1D(nn.Module):
    """Stack of dense layers with concatenated skip connections."""
    def __init__(self, num_layers: int, in_channels: int, growth_rate: int, drop_rate: float = 0.2):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(_DenseLayer1D(in_channels + i * growth_rate, growth_rate, drop_rate=drop_rate))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Transition1D(nn.Module):
    """Transition layer between dense blocks: BN → Conv1D(1×1) → AvgPool1D."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_channels)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(F.relu(self.bn(x))))


class DenseNet1D(nn.Module):
    """
    1D DenseNet for acoustic time-series classification.
    
    Architecture:
        Conv1d(7) → MaxPool → DenseBlock1 → Trans1 → DenseBlock2 → Trans2 → DenseBlock3 → GAP → FC
    
    Args:
        in_channels: Number of input sensor channels (1 for mono mic, 3 for tri-axial accelerometer)
        num_classes: Output classes (2: normal_flow vs leak)
        growth_rate: Feature maps added per dense layer
        block_config: Tuple of number of layers in each dense block
        init_features: Initial convolution output channels
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        growth_rate: int = 16,
        block_config: Tuple[int, ...] = (4, 4, 4),
        init_features: int = 32,
        drop_rate: float = 0.2
    ):
        super().__init__()
        # Initial convolution
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, init_features, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )

        # Dense blocks + transitions
        n_feat = init_features
        blocks = []
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock1D(num_layers, n_feat, growth_rate, drop_rate)
            blocks.append(block)
            n_feat += num_layers * growth_rate
            if i < len(block_config) - 1:
                trans = _Transition1D(n_feat, n_feat // 2)
                blocks.append(trans)
                n_feat = n_feat // 2

        self.features = nn.Sequential(*blocks)
        self.final_bn = nn.BatchNorm1d(n_feat)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(n_feat, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        self.n_feat = n_feat

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = F.relu(self.final_bn(x))
        x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        return self.classifier(x)

    def predict_with_uncertainty(self, x: torch.Tensor) -> Dict[str, Any]:
        """Run inference and return class probabilities + uncertainty."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            confidence, pred_class = probs.max(dim=1)
            uncertainty = 1.0 - confidence
        return {
            "predictions": pred_class.cpu().numpy(),
            "confidences": confidence.cpu().numpy(),
            "uncertainties": uncertainty.cpu().numpy(),
            "probabilities": probs.cpu().numpy()
        }


# ─────────────────────── Synthetic Acoustic Data Generator ──────────────────────

class AcousticLeakDataset(Dataset):
    """
    Generates synthetic acoustic/vibration signals that model real-world
    pipeline monitoring scenarios.

    Normal flow:
        - Smooth laminar flow hum (low freq 5-30 Hz dominant)
        - Low amplitude vibration envelope
        - Minimal high-frequency content

    Leak signals:
        - Turbulent broadband noise (50-500 Hz range)
        - Higher amplitude, irregular bursts
        - Characteristic spectral peaks at leak resonance frequencies
        - Amplitude modulation from pressure fluctuations
    """
    CLASSES = ["normal_flow", "leak"]

    def __init__(self, n_samples: int = 2000, signal_length: int = 2048, sample_rate: int = 8000, seed: int = 42):
        super().__init__()
        self.rng = np.random.RandomState(seed)
        self.signal_length = signal_length
        self.sample_rate = sample_rate
        self.signals, self.labels = self._generate(n_samples)

    def _generate(self, n: int):
        signals = []
        labels = []
        t = np.linspace(0, self.signal_length / self.sample_rate, self.signal_length, dtype=np.float32)

        for i in range(n):
            is_leak = i % 2  # balanced classes
            if is_leak:
                # Leak signal: turbulent broadband + resonance peaks + amplitude modulation
                sig = np.zeros_like(t)
                # Broadband turbulent noise
                sig += self.rng.normal(0, 0.3, len(t)).astype(np.float32)
                # Leak resonance frequencies (characteristic of pipe geometry)
                for freq in [120, 240, 360]:
                    phase = self.rng.uniform(0, 2 * np.pi)
                    amp = self.rng.uniform(0.2, 0.6)
                    sig += amp * np.sin(2 * np.pi * freq * t + phase).astype(np.float32)
                # Amplitude modulation (pressure oscillation)
                mod_freq = self.rng.uniform(2, 8)
                sig *= (1.0 + 0.4 * np.sin(2 * np.pi * mod_freq * t)).astype(np.float32)
                # Occasional burst transients
                n_bursts = self.rng.randint(1, 4)
                for _ in range(n_bursts):
                    center = self.rng.randint(100, len(t) - 100)
                    width = self.rng.randint(20, 80)
                    burst = self.rng.normal(0, 0.8, width).astype(np.float32)
                    sig[center:center + width] += burst[:min(width, len(t) - center)]
            else:
                # Normal flow: laminar hum + minimal noise
                sig = np.zeros_like(t)
                # Low-frequency laminar flow hum
                for freq in [8, 16, 24]:
                    phase = self.rng.uniform(0, 2 * np.pi)
                    amp = self.rng.uniform(0.05, 0.15)
                    sig += amp * np.sin(2 * np.pi * freq * t + phase).astype(np.float32)
                # Very low ambient noise
                sig += self.rng.normal(0, 0.02, len(t)).astype(np.float32)

            # Normalize to [-1, 1]
            max_val = np.abs(sig).max() + 1e-8
            sig = sig / max_val

            signals.append(sig.astype(np.float32))
            labels.append(is_leak)

        return np.array(signals), np.array(labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Shape: (1, signal_length) for 1-channel input
        return torch.from_numpy(self.signals[idx]).unsqueeze(0), self.labels[idx]


# ───────────────────────── Training & Evaluation Engine ─────────────────────────

class AcousticLeakDetector:
    """
    End-to-end acoustic pipeline leak detection system.
    Trains a 1D DenseNet on acoustic vibration signals and evaluates performance.
    """
    def __init__(self, device: str = None, model_save_dir: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_save_dir = Path(model_save_dir) if model_save_dir else Path(__file__).resolve().parent.parent / "models"
        self.model = None
        self.class_names = AcousticLeakDataset.CLASSES

    def train_and_evaluate(
        self,
        n_samples: int = 3000,
        signal_length: int = 2048,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-3,
        val_split: float = 0.2,
        test_split: float = 0.15
    ) -> Dict[str, Any]:
        """
        Full training pipeline:
          1. Generate synthetic acoustic data
          2. Split into train/val/test
          3. Train 1D DenseNet on GPU
          4. Evaluate on held-out test set
          5. Return comprehensive metrics
        """
        print(f"\n{'='*65}")
        print(f"  ACOUSTIC PIPELINE LEAK DETECTION - 1D DenseNet Training")
        print(f"{'='*65}")
        print(f"  Device:         {self.device}")
        print(f"  Samples:        {n_samples}")
        print(f"  Signal Length:   {signal_length} samples")
        print(f"  Epochs:         {epochs}")
        print(f"  Batch Size:     {batch_size}")

        # 1. Generate dataset
        dataset = AcousticLeakDataset(n_samples=n_samples, signal_length=signal_length)
        n_test = int(len(dataset) * test_split)
        n_val = int(len(dataset) * val_split)
        n_train = len(dataset) - n_val - n_test
        train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test],
                                                  generator=torch.Generator().manual_seed(42))
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        print(f"  Train/Val/Test: {n_train}/{n_val}/{n_test}")

        # 2. Build model
        self.model = DenseNet1D(
            in_channels=1,
            num_classes=2,
            growth_rate=16,
            block_config=(4, 4, 4),
            init_features=32,
            drop_rate=0.2
        ).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  Model Params:   {total_params:,}")

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        # 3. Training loop
        best_val_acc = 0.0
        train_losses = []
        val_accs = []
        
        for epoch in range(1, epochs + 1):
            # Train
            self.model.train()
            epoch_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * x.size(0)
            epoch_loss /= n_train
            train_losses.append(epoch_loss)
            scheduler.step()

            # Validate
            self.model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(self.device), y.to(self.device)
                    preds = self.model(x).argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)
            val_acc = correct / total
            val_accs.append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{epochs}  Loss: {epoch_loss:.4f}  Val Acc: {val_acc*100:.1f}%")

        # Restore best model
        self.model.load_state_dict(best_state)

        # 4. Test evaluation
        metrics = self._evaluate_test(test_loader)
        metrics["total_params"] = total_params
        metrics["training_epochs"] = epochs
        metrics["best_val_accuracy"] = round(best_val_acc * 100, 2)

        # 5. Save model
        model_path = self.model_save_dir / "acoustic_leak_densenet1d.pt"
        torch.save(self.model.state_dict(), str(model_path))
        metrics["model_path"] = str(model_path)
        print(f"\n  Model saved to: {model_path}")

        return metrics

    def _evaluate_test(self, test_loader: DataLoader) -> Dict[str, Any]:
        """Evaluate on test set: Precision, Recall, F1, ROC-AUC, Latency."""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        latencies = []

        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(self.device)
                t0 = time.perf_counter()
                logits = self.model(x)
                torch.cuda.synchronize() if "cuda" in self.device else None
                lat = (time.perf_counter() - t0) * 1000
                latencies.append(lat / x.size(0))  # per-sample

                probs = F.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # Confusion matrix
        tp = int(((all_preds == 1) & (all_labels == 1)).sum())
        fp = int(((all_preds == 1) & (all_labels == 0)).sum())
        fn = int(((all_preds == 0) & (all_labels == 1)).sum())
        tn = int(((all_preds == 0) & (all_labels == 0)).sum())

        precision = tp / (tp + fp + 1e-16)
        recall = tp / (tp + fn + 1e-16)
        f1 = 2 * precision * recall / (precision + recall + 1e-16)
        accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-16)

        # ROC-AUC (manual trapezoidal)
        roc_auc = self._compute_roc_auc(all_labels, all_probs)

        avg_latency = float(np.mean(latencies))

        metrics = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1": round(f1 * 100, 2),
            "accuracy": round(accuracy * 100, 2),
            "roc_auc": round(roc_auc * 100, 2),
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "total_test_samples": len(all_labels),
            "average_latency_ms": round(avg_latency, 3),
            "throughput_samples_per_sec": round(1000.0 / avg_latency, 1) if avg_latency > 0 else 0,
            "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn}
        }

        print(f"\n  ── Test Results ──")
        print(f"  Accuracy:    {metrics['accuracy']}%")
        print(f"  Precision:   {metrics['precision']}%")
        print(f"  Recall:      {metrics['recall']}%")
        print(f"  F1-Score:    {metrics['f1']}%")
        print(f"  ROC-AUC:     {metrics['roc_auc']}%")
        print(f"  Latency:     {metrics['average_latency_ms']} ms/sample")
        print(f"  Confusion:   TP={tp} FP={fp} TN={tn} FN={fn}")

        return metrics

    @staticmethod
    def _compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Compute ROC-AUC using trapezoidal integration."""
        desc_score_indices = np.argsort(y_scores)[::-1]
        y_scores = y_scores[desc_score_indices]
        y_true = y_true[desc_score_indices]

        n_pos = y_true.sum()
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.5

        tpr_prev = 0.0
        fpr_prev = 0.0
        auc = 0.0
        tp = 0
        fp = 0

        for i in range(len(y_true)):
            if y_true[i] == 1:
                tp += 1
            else:
                fp += 1
            tpr = tp / n_pos
            fpr = fp / n_neg
            auc += (fpr - fpr_prev) * (tpr + tpr_prev) / 2
            tpr_prev = tpr
            fpr_prev = fpr

        return float(auc)

    def predict_signal(self, signal: np.ndarray) -> Dict[str, Any]:
        """
        Run inference on a single raw acoustic signal.
        Args:
            signal: 1D numpy array of shape (signal_length,)
        Returns:
            Detection result with class, confidence, and uncertainty.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Train or load weights first.")

        self.model.eval()
        x = torch.from_numpy(signal).float().unsqueeze(0).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)
        if "cuda" in self.device:
            torch.cuda.synchronize()
        latency = (time.perf_counter() - t0) * 1000

        conf, pred_cls = probs.max(dim=1)
        cls_name = self.class_names[pred_cls.item()]
        confidence = float(conf.item())

        return {
            "class_name": cls_name,
            "class_id": int(pred_cls.item()),
            "confidence": round(confidence, 4),
            "uncertainty": round(1.0 - confidence, 4),
            "leak_probability": round(float(probs[0, 1].item()), 4),
            "latency_ms": round(latency, 3)
        }
