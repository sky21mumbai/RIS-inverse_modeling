"""
Training Manager for Conditional Variational Autoencoder (CVAE).
Optimizes reconstruction loss and KL divergence with beta weighting, TensorBoard logging,
early stopping, and checkpoint saving.
"""

import os
import time
from typing import Dict, Any, Optional, List
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .cvae import RIS_CVAE
from .loss import CVAELoss


class CVAETrainer:
    """
    Trainer class for RIS_CVAE model.
    """

    def __init__(
        self,
        model: RIS_CVAE,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        training_cfg = config.get("training", {})
        lr = float(training_cfg.get("learning_rate", 1e-4))
        weight_decay = float(training_cfg.get("weight_decay", 1e-5))
        beta = float(training_cfg.get("beta", 0.001))

        self.criterion = CVAELoss(beta=beta)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        patience = int(training_cfg.get("scheduler_patience", 15))
        factor = float(training_cfg.get("scheduler_factor", 0.5))
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", patience=patience, factor=factor)

        self.early_stop_patience = int(training_cfg.get("early_stop_patience", 30))

        save_dir = config.get("checkpoint", {}).get("save_dir", "experiments/checkpoints/cvae")
        os.makedirs(save_dir, exist_ok=True)
        self.save_dir = save_dir

        log_dir = config.get("logging", {}).get("log_dir", "experiments/logs/cvae")
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_recon": [],
            "val_recon": [],
            "train_kl": [],
            "val_kl": [],
        }

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss, total_recon, total_kl = 0.0, 0.0, 0.0

        for patterns, conditions in dataloader:
            patterns = patterns.to(self.device)
            conditions = conditions.to(self.device)

            self.optimizer.zero_grad()
            recon_patterns, mu, logvar, _ = self.model(patterns, conditions)

            loss, metrics = self.criterion(recon_patterns, patterns, mu, logvar)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            n = patterns.size(0)
            total_loss += loss.item() * n
            total_recon += metrics["recon_loss"] * n
            total_kl += metrics["kl_loss"] * n

        num_samples = len(dataloader.dataset)
        return {
            "total_loss": total_loss / num_samples,
            "recon_loss": total_recon / num_samples,
            "kl_loss": total_kl / num_samples,
        }

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss, total_recon, total_kl = 0.0, 0.0, 0.0

        with torch.no_grad():
            for patterns, conditions in dataloader:
                patterns = patterns.to(self.device)
                conditions = conditions.to(self.device)

                recon_patterns, mu, logvar, _ = self.model(patterns, conditions)
                loss, metrics = self.criterion(recon_patterns, patterns, mu, logvar)

                n = patterns.size(0)
                total_loss += loss.item() * n
                total_recon += metrics["recon_loss"] * n
                total_kl += metrics["kl_loss"] * n

        num_samples = len(dataloader.dataset)
        return {
            "total_loss": total_loss / num_samples,
            "recon_loss": total_recon / num_samples,
            "kl_loss": total_kl / num_samples,
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 200,
        checkpoint_filename: str = "best_cvae.pt",
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        best_val_loss = float("inf")
        patience_counter = 0

        if verbose:
            print(f"Device: {self.device} | Training CVAE on {len(train_loader.dataset)} samples...")

        for epoch in range(1, epochs + 1):
            train_m = self.train_epoch(train_loader)
            val_m = self.evaluate(val_loader)

            self.scheduler.step(val_m["total_loss"])

            # Log to TensorBoard
            self.writer.add_scalar("Loss/Total_Train", train_m["total_loss"], epoch)
            self.writer.add_scalar("Loss/Total_Val", val_m["total_loss"], epoch)
            self.writer.add_scalar("Loss/Recon_Train", train_m["recon_loss"], epoch)
            self.writer.add_scalar("Loss/Recon_Val", val_m["recon_loss"], epoch)
            self.writer.add_scalar("Loss/KL_Train", train_m["kl_loss"], epoch)
            self.writer.add_scalar("Loss/KL_Val", val_m["kl_loss"], epoch)

            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(train_m["total_loss"])
            self.history["val_loss"].append(val_m["total_loss"])
            self.history["train_recon"].append(train_m["recon_loss"])
            self.history["val_recon"].append(val_m["recon_loss"])
            self.history["train_kl"].append(train_m["kl_loss"])
            self.history["val_kl"].append(val_m["kl_loss"])

            if verbose and (epoch % 20 == 0 or epoch == epochs or epoch == 1):
                print(
                    f"Epoch [{epoch:4d}/{epochs}] - "
                    f"Train Loss: {train_m['total_loss']:.6f} (Recon: {train_m['recon_loss']:.6f}, KL: {train_m['kl_loss']:.4f}) | "
                    f"Val Loss: {val_m['total_loss']:.6f} (Recon: {val_m['recon_loss']:.6f}, KL: {val_m['kl_loss']:.4f})"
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
        if verbose:
            print(f"CVAE Training completed! Best Validation Loss: {best_val_loss:.6f}")
        return self.history
