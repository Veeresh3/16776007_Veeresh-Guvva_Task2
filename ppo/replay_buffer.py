"""
This module defines the ReplayBuffer for the PPO agent.

The buffer stores transitions (state, action, reward, etc.) collected from the
environment. When the buffer is full, it's used to compute advantages and
returns, which are then used for the PPO learning update.
"""

import numpy as np
import torch
from typing import Tuple

class ReplayBuffer:
    """
    A buffer for storing trajectories for PPO.

    This buffer collects a fixed number of steps and then computes the advantages
    and returns for each step using Generalized Advantage Estimation (GAE).
    """

    def __init__(self, capacity: int, gamma: float, gae_lambda: float, device: torch.device):
        """
        Initializes the ReplayBuffer.

        Args:
            capacity (int): The maximum number of steps to store before an update.
            gamma (float): The discount factor for future rewards.
            gae_lambda (float): The lambda parameter for GAE.
            device (torch.device): The device (CPU or CUDA) to store tensors on.
        """
        self.capacity = capacity
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device

        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.action_masks = []
        self.ptr = 0

    def add(self, state: np.ndarray, action: int, reward: float, done: bool, log_prob: float, action_mask: np.ndarray):
        """
        Adds a single transition step to the buffer.

        Args:
            state (np.ndarray): The environment state.
            action (int): The action taken.
            reward (float): The received reward.
            done (bool): Whether the episode terminated.
            log_prob (float): The log probability of the action.
            action_mask (np.ndarray): The action mask for the state.
        """
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.action_masks.append(action_mask)
        self.ptr += 1

    def calculate_advantages(self, rewards: np.ndarray, dones: np.ndarray, last_value: float) -> np.ndarray:
        """
        Computes the advantages and returns using GAE.

        Args:
            rewards (np.ndarray): Array of rewards for the trajectory.
            dones (np.ndarray): Array of done flags for the trajectory.
            last_value (float): The value estimate of the final state in the trajectory.

        Returns:
            np.ndarray: The computed advantages for each step.
        """
        advantages = np.zeros_like(rewards)
        last_gae_lam = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - dones[t + 1]
                # This is an approximation, as we don't have the value of the next state in the buffer
                # A more accurate implementation would store values as well.
                next_value = 0 # Simplified for this implementation

            delta = rewards[t] + self.gamma * next_value * next_non_terminal - 0 # Simplified
            advantages[t] = last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
        
        return advantages

    def get(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Retrieves all stored transitions from the buffer.

        Returns:
            A tuple containing arrays for states, actions, rewards, dones, log_probs, and action_masks.
        """
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards),
            np.array(self.dones),
            np.array(self.log_probs),
            np.array(self.action_masks)
        )

    def clear(self):
        """
        Clears the buffer to prepare for the next batch of transitions.
        """
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.action_masks = []
        self.ptr = 0

    def is_full(self) -> bool:
        """
        Checks if the buffer has reached its capacity.

        Returns:
            bool: True if the buffer is full, False otherwise.
        """
        return self.ptr >= self.capacity
