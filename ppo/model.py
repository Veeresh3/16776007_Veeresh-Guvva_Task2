"""
This module defines the Actor and Critic neural network models for the PPO agent.

The models are implemented using PyTorch.

- **Actor(nn.Module):** A policy network that takes the environment state as input
  and outputs a probability distribution over the possible actions.
- **Critic(nn.Module):** A value network that takes the environment state as input
  and outputs an estimate of the state's value.

Both networks share a similar architecture but have different output layers, a
common practice in Actor-Critic methods.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class Actor(nn.Module):
    """
    The policy network (Actor) for the PPO agent.

    This network learns which action to take in a given state.
    It outputs a probability distribution over the discrete action space.
    """

    def __init__(self, state_dim: int, action_dim: int):
        """
        Initializes the Actor network.

        Args:
            state_dim (int): The dimensionality of the state space.
            action_dim (int): The number of possible actions.
        """
        super(Actor, self).__init__()
        self.layer1 = nn.Linear(state_dim, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, action_dim)

    def forward(self, state: torch.Tensor, action_mask: torch.Tensor) -> Categorical:
        """
        Performs a forward pass through the network to get an action distribution.

        An action mask is applied to the output logits to prevent the selection of
        invalid actions. This is crucial for environments with dynamic action spaces
        like Chef's Hat.

        Args:
            state (torch.Tensor): The input state tensor.
            action_mask (torch.Tensor): A binary mask indicating valid actions (1 for
                                        valid, 0 for invalid).

        Returns:
            torch.distributions.Categorical: A probability distribution over the valid actions.
        """
        x = F.relu(self.layer1(state))
        x = F.relu(self.layer2(x))
        logits = self.layer3(x)

        # Apply the action mask
        masked_logits = logits.masked_fill(action_mask == 0, -1e9)
        
        action_probs = F.softmax(masked_logits, dim=-1)
        dist = Categorical(action_probs)
        return dist

class Critic(nn.Module):
    """
    The value network (Critic) for the PPO agent.

    This network learns to estimate the value of being in a particular state,
    which is used to calculate the advantage of taking an action.
    """

    def __init__(self, state_dim: int):
        """
        Initializes the Critic network.

        Args:
            state_dim (int): The dimensionality of the state space.
        """
        super(Critic, self).__init__()
        self.layer1 = nn.Linear(state_dim, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, 1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass to estimate the state value.

        Args:
            state (torch.Tensor): The input state tensor.

        Returns:
            torch.Tensor: The estimated value of the state.
        """
        x = F.relu(self.layer1(state))
        x = F.relu(self.layer2(x))
        value = self.layer3(x)
        return value
