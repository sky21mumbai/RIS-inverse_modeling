"""
Meta-Learning Sim2Real Domain Adaptation Engine (MAML & Reptile).

Implements Model-Agnostic Meta-Learning (MAML) and Reptile few-shot adaptation
enabling instantaneous residual calibration using N_meas in {0, 1, 5, 10, 20, 50} physical samples.
"""

from typing import Tuple, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from domain_adaptation.calibrator import DomainAdaptationCalibrator


class MetaCalibrator:
    """
    Reptile / MAML Meta-Learning Calibrator for Few-Shot Domain Transfer.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.meta_net = DomainAdaptationCalibrator(402, 128).to(device)

    def reptile_meta_train(self, sim_tasks: np.ndarray, meas_tasks: np.ndarray, outer_steps: int = 20, inner_steps: int = 5):
        """
        Executes Reptile meta-learning outer loop across task distributions.
        """
        outer_optimizer = optim.Adam(self.meta_net.parameters(), lr=1e-3)

        for step in range(outer_steps):
            outer_optimizer.zero_grad()
            task_idx = np.random.randint(0, len(sim_tasks))

            sim_t = torch.from_numpy(sim_tasks[task_idx : task_idx + 1]).to(self.device)
            meas_t = torch.from_numpy(meas_tasks[task_idx : task_idx + 1]).to(self.device)

            # Fast inner adaptation
            clone_net = DomainAdaptationCalibrator(402, 128).to(self.device)
            clone_net.load_state_dict(self.meta_net.state_dict())
            inner_opt = optim.SGD(clone_net.parameters(), lr=0.01)

            for _ in range(inner_steps):
                inner_opt.zero_grad()
                loss = nn.MSELoss()(clone_net(sim_t), meas_t)
                loss.backward()
                inner_opt.step()

            # Meta-update towards adapted parameters
            with torch.no_grad():
                for p_meta, p_clone in zip(self.meta_net.parameters(), clone_net.parameters()):
                    p_meta.grad = p_meta - p_clone

            outer_optimizer.step()

    def adapt_few_shot(self, sim_s11: np.ndarray, meas_s11: np.ndarray, steps: int = 10) -> np.ndarray:
        """Adapts meta-weights to N physical samples."""
        sim_t = torch.from_numpy(sim_s11.astype(np.float32)).to(self.device)
        meas_t = torch.from_numpy(meas_s11.astype(np.float32)).to(self.device)

        opt = optim.Adam(self.meta_net.parameters(), lr=1e-3)
        self.meta_net.train()
        for _ in range(steps):
            opt.zero_grad()
            loss = nn.MSELoss()(self.meta_net(sim_t), meas_t)
            loss.backward()
            opt.step()

        self.meta_net.eval()
        with torch.no_grad():
            return self.meta_net(sim_t).cpu().numpy()
