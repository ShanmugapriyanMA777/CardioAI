"""Reproducible PyTorch trainer for multi-label ECG classification."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.utils import get_device, get_logger, save_json

logger = get_logger("cardioai.trainer")


def _safe_macro_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    scores = []
    for c in range(y_true.shape[1]):
        if len(np.unique(y_true[:, c])) == 2:
            scores.append(roc_auc_score(y_true[:, c], y_prob[:, c]))
    return float(np.mean(scores)) if scores else 0.0


def _safe_macro_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    scores = []
    for c in range(y_true.shape[1]):
        if len(np.unique(y_true[:, c])) == 2:
            scores.append(average_precision_score(y_true[:, c], y_prob[:, c]))
    return float(np.mean(scores)) if scores else 0.0


class ECGTrainer:
    """Full-featured PyTorch training loop with early stopping and experiment logging."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        model_name: str,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 20,
        warmup_epochs: int = 2,
        patience: int = 6,
        grad_clip_norm: float = 1.0,
        mixed_precision: bool = False,
        checkpoint_dir: str | Path = "checkpoints",
        experiment_dir: str | Path = "experiments",
        device: Optional[torch.device] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.model_name = model_name
        self.epochs = epochs
        self.warmup_epochs = min(warmup_epochs, max(0, epochs - 1))
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.use_amp = bool(mixed_precision and self.device.type == "cuda")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.experiment_dir = Path(experiment_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata or {}

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = self._build_scheduler()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if self.use_amp else None

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        def lr_lambda(epoch: int) -> float:
            if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
                return float(epoch + 1) / float(self.warmup_epochs)
            progress = float(epoch - self.warmup_epochs) / float(
                max(1, self.epochs - self.warmup_epochs)
            )
            return max(0.02, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_samples = 0
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp and self.scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = self.model(x)
                    loss = self.criterion(logits, y)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(x)
                loss = self.criterion(logits, y)
                loss.backward()
                if self.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.optimizer.step()

            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs
        return total_loss / max(1, n_samples)

    @torch.no_grad()
    def predict_loader(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (logits, probs, targets, mean_loss)."""
        self.model.eval()
        all_logits: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        total_loss = 0.0
        n_samples = 0
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            logits = self.model(x)
            loss = self.criterion(logits, y)
            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs
            all_logits.append(logits.detach().cpu().numpy())
            all_targets.append(y.detach().cpu().numpy())
        logits_arr = np.concatenate(all_logits, axis=0)
        targets_arr = np.concatenate(all_targets, axis=0)
        probs_arr = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -40.0, 40.0)))
        return logits_arr, probs_arr, targets_arr, total_loss / max(1, n_samples)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, Any]:
        """Run full training with validation monitoring and best-checkpoint restoration."""
        t_start = time.time()
        best_val_auroc = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        epochs_no_improve = 0
        history: List[Dict[str, Any]] = []

        for epoch in range(1, self.epochs + 1):
            ep_t0 = time.time()
            cur_lr = self.optimizer.param_groups[0]["lr"]
            train_loss = self._train_epoch(train_loader)
            _, val_probs, val_targets, val_loss = self.predict_loader(val_loader)
            self.scheduler.step()

            val_auroc = _safe_macro_auroc(val_targets, val_probs)
            val_auprc = _safe_macro_auprc(val_targets, val_probs)
            val_f1 = float(f1_score(val_targets, (val_probs >= 0.5).astype(int), average="macro", zero_division=0))
            ep_sec = time.time() - ep_t0

            row = {
                "epoch": epoch,
                "lr": round(float(cur_lr), 7),
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_auroc": round(val_auroc, 5),
                "val_macro_auprc": round(val_auprc, 5),
                "val_macro_f1_05": round(val_f1, 5),
                "epoch_sec": round(ep_sec, 2),
            }
            history.append(row)
            logger.info(
                "[%s] ep %02d/%02d | loss %.4f/%.4f | val AUROC %.4f | AUPRC %.4f | F1@0.5 %.4f | %.1fs",
                self.model_name, epoch, self.epochs, train_loss, val_loss,
                val_auroc, val_auprc, val_f1, ep_sec,
            )

            if val_auroc > best_val_auroc + 1e-4:
                best_val_auroc = val_auroc
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_no_improve = 0
                ckpt_path = self.checkpoint_dir / f"{self.model_name}_best.pt"
                torch.save(
                    {
                        "model_name": self.model_name,
                        "epoch": best_epoch,
                        "val_macro_auroc": best_val_auroc,
                        "state_dict": best_state,
                        "metadata": self.metadata,
                    },
                    ckpt_path,
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info("[%s] Early stopping at epoch %d (best epoch %d).", self.model_name, epoch, best_epoch)
                    break

        total_sec = time.time() - t_start
        self.model.load_state_dict(best_state)

        summary = {
            "model_name": self.model_name,
            "best_epoch": best_epoch,
            "best_val_macro_auroc": round(best_val_auroc, 5),
            "epochs_completed": len(history),
            "total_train_sec": round(total_sec, 2),
            "avg_epoch_sec": round(total_sec / max(1, len(history)), 2),
            "device": str(self.device),
            "num_parameters": int(sum(p.numel() for p in self.model.parameters() if p.requires_grad)),
            "metadata": self.metadata,
            "history": history,
        }
        save_json(summary, self.experiment_dir / f"{self.model_name}_history.json")
        return summary
