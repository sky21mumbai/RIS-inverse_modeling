"""
Temperature Scheduler Module for Gumbel-Sinkhorn Discretization.
Manages exponential annealing of temperature tau from tau_0 (1.0) to tau_min (0.1).
"""

import math


class TemperatureScheduler:
    """
    Exponential temperature decay scheduler for Gumbel-Sinkhorn discretization.
    """

    def __init__(
        self,
        temp_init: float = 1.0,
        temp_min: float = 0.1,
        decay_rate: float = 0.95,
    ):
        self.temp_init = temp_init
        self.temp_min = temp_min
        self.decay_rate = decay_rate
        self.current_temp = temp_init
        self.step_count = 0

    def step(self) -> float:
        """Decrements step count and updates current temperature."""
        self.step_count += 1
        self.current_temp = max(self.temp_min, self.temp_init * (self.decay_rate ** self.step_count))
        return self.current_temp

    def get_temperature(self) -> float:
        """Returns current temperature."""
        return self.current_temp

    def reset(self):
        """Resets scheduler to initial temperature."""
        self.current_temp = self.temp_init
        self.step_count = 0
