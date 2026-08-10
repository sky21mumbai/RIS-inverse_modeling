"""
Advanced Training Manager for Forward Electromagnetic Prediction Neural Networks.
Implements response normalization (S11Scaler), gradient clipping, early stopping,
learning rate scheduling, CombinedPhysicsLoss, and checkpoint saving.
"""

import os
import time
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .mlp import ForwardMLP
from utils.physics_losses import CombinedPhysicsLoss
from data.preprocessing import S11Scaler


class ForwardModelTrainer:
    """
    Advanced Trainer for Forward Electromagnetic Predictor Models.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        scaler: Optional[S11Scaler] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.scaler = scaler

        training_cfg = config.get("training", {})
        lr = float(training_cfg.get("learning_rate", 1e-4))
        weight_decay = float(training_cfg.get("weight_decay", 1e-5))

        self.grad_clip = float(training_cfg.get("grad_clip", 1.0))
        self.early_stop_patience = int(training_cfg.get("early_stop_patience", 30))

        # Loss function
        w_comp = float(training_cfg.get("weight_complex", 1.0))
        w_mag = float(training_cfg.get("weight_mag", 0.5))
        w_res = float(training_cfg.get("weight_resonance", 0.2))
        w_eng = float(training_cfg.get("weight_energy", 0.1))

        self.criterion = CombinedPhysicsLoss(
            weight_complex=w_comp, weight_mag=w_mag, weight_resonance=w_res, weight_energy=w_eng
        )

        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        scheduler_type = training_cfg.get("scheduler", "plateau").lower()
        if scheduler_type == "cosine":
            epochs = int(training_cfg.get("epochs", 500))
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        else:
            patience = int(training_cfg.get("scheduler_patience", 15))
            factor = float(training_cfg.get("scheduler_factor", 0.5))
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", patience=patience, factor=factor)

        save_dir = config.get("checkpoint", {}).get("save_dir", "experiments/checkpoints/forward_model")
        os.makedirs(save_dir, exist_ok=True)
        self.save_dir = save_dir

        log_dir = config.get("logging", {}).get("log_dir", "experiments/logs/forward_model")
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_complex": [],
            "val_complex": [],
            "train_mag": [],
            "val_mag": [],
        }

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss, total_complex, total_mag = 0.0, 0.0, 0.0

        for patterns, responses in dataloader:
            patterns = patterns.to(self.device)
            responses = responses.to(self.device)

            if self.scaler is not None:
                responses_fit = self.scaler.transform(responses)
            else:
                responses_fit = responses

            self.optimizer.zero_grad()
            preds = self.model(patterns)
            loss, metrics = self.criterion(preds, responses_fit)

            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
            self.optimizer.step()

            n = patterns.size(0)
            total_loss += loss.item() * n
            total_complex += metrics["l_complex"] * n
            total_mag += metrics["l_mag"] * n

        num_samples = len(dataloader.dataset)
        return {
            "total_loss": total_loss / num_samples,
            "l_complex": total_complex / num_samples,
            "l_mag": total_mag / num_samples,
        }

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss, total_complex, total_mag = 0.0, 0.0, 0.0

        with torch.no_grad():
            for patterns, responses in dataloader:
                patterns = patterns.to(self.device)
                responses = responses.to(self.device)

                if self.scaler is not None:
                    responses_fit = self.scaler.transform(responses)
                else:
                    responses_fit = responses

                preds = self.model(patterns)
                loss, metrics = self.criterion(preds, responses_fit)

                n = patterns.size(0)
                total_loss += loss.item() * n
                total_complex += metrics["l_complex"] * n
                total_mag += metrics["l_mag"] * n

        num_samples = len(dataloader.dataset)
        return {
            "total_loss": total_loss / num_samples,
            "l_complex": total_complex / num_samples,
            "l_mag": total_mag / num_samples,
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 500,
        checkpoint_filename: str = "best_forward_model.pt",
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        best_val_loss = float("inf")
        patience_counter = 0

        if self.scaler is not None and not self.scaler.is_fitted:
            train_res_list = [r.numpy() for _, r in train_loader]
            if train_res_list:
                concat_res = np.concatenate(train_res_list, axis=0)
                self.scaler.fit(concat_res)

        for epoch in range(1, epochs + 1):
            train_m = self.train_epoch(train_loader)
            val_m = self.evaluate(val_loader)

            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_m["total_loss"])
            else:
                self.scheduler.step()

            # Record history
            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(train_m["total_loss"])
            self.history["val_loss"].append(val_m["total_loss"])
            self.history["train_complex"].append(train_m["l_complex"])
            self.history["val_complex"].append(val_m["l_complex"])
            self.history["train_mag"].append(train_m["l_mag"])
            self.history["val_mag"].append(val_m["l_mag"])

            if verbose and (epoch % 50 == 0 or epoch == epochs or epoch == 1):
                print(
                    f"Epoch [{epoch:4d}/{epochs}] - "
                    f"Train Loss: {train_m['total_loss']:.6f} (Complex: {train_m['l_complex']:.6f}) | "
                    f"Val Loss: {val_m['total_loss']:.6f} (Complex: {val_m['l_complex']:.6f})"
                )

            if val_m["total_loss"] < best_val_loss:
                best_val_loss = val_m["total_loss"]
                patience_counter = 0
                checkpoint_path = os.path.join(self.save_dir, checkpoint_filename)
                torch.save(self.model.state_dict(), checkpoint_path)
            else:
                patience_counter += 1
                if patience_counter >= self.early_stop_patience:
                    if verbose:
                        print(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.6f}")
                    break

        self.writer.close()
        return self.history
