"""
Closed-Loop Reinforcement Learning RIS Optimizer Engine.

Runs PPO policy training loop interacting with Forward Predictor environment,
computing multi-objective rewards and updating Actor-Critic parameters.
"""

from typing import Tuple, Dict, Any, List
import numpy as np
import torch
import torch.optim as optim

from autonomous_design.agent import PPORISAgent
from autonomous_design.reward import RISRewardCalculator
from autonomous_design.memory import RISDesignMemory
from models.forward_model.inference import ForwardPredictor


class ClosedLoopRISOptimizer:
    """
    Manages autonomous closed-loop RL optimization over target S11 spectra.
    """

    def __init__(
        self,
        forward_predictor: ForwardPredictor,
        device: torch.device,
        lr: float = 1e-3,
    ):
        self.device = device
        self.forward_predictor = forward_predictor
        self.agent = PPORISAgent(402, 32).to(device)
        self.reward_calculator = RISRewardCalculator()
        self.memory = RISDesignMemory(max_capacity=500)
        self.optimizer = optim.Adam(self.agent.parameters(), lr=lr)

    def optimize_target(
        self,
        target_s11: np.ndarray,
        episodes: int = 80,
        batch_size: int = 32,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Runs RL policy search for target_s11 spectrum.

        Args:
            target_s11: (402,) target S11 spectrum.
            episodes: Training episode count.
            batch_size: Action batch size per episode.

        Returns:
            Tuple of (top_designs_list, best_reward).
        """
        state_t = torch.from_numpy(target_s11.astype(np.float32)).unsqueeze(0).repeat(batch_size, 1).to(self.device)

        best_reward = -1.0

        for ep in range(episodes):
            self.optimizer.zero_grad()

            actions, log_probs, values = self.agent.select_action(state_t)
            patterns_np = actions.cpu().numpy().astype(np.uint8)

            preds_np = self.forward_predictor.predict(patterns_np)  # (batch_size, 402)

            rewards = []
            for b in range(batch_size):
                pat = patterns_np[b]
                pred = preds_np[b]
                mse = float(np.mean((pred - target_s11) ** 2))
                rew = self.reward_calculator.compute_reward(pred, target_s11, pat)
                rewards.append(rew)
                self.memory.add(pat, mse, rew, pred)

                if rew > best_reward:
                    best_reward = rew

            rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32).unsqueeze(1)
            advantages = rewards_t - values

            actor_loss = -torch.mean(log_probs * advantages.detach())
            critic_loss = torch.mean(advantages ** 2)

            total_loss = actor_loss + 0.5 * critic_loss
            total_loss.backward()
            self.optimizer.step()

        top_list, _ = self.memory.get_top_k(k=10)
        return top_list, best_reward
