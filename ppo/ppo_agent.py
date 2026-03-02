"""
This module defines the PPOAgent, which is the core of the reinforcement learning
logic. It integrates the Actor and Critic models, the replay buffer, and the
reward shaping logic to learn a policy for the Chef's Hat environment.

The agent is designed to be a subclass of `chefs_hat_gym.agents.BaseAgent`,
making it directly compatible with the Chef's Hat Gym environment runner.
"""

import os
import torch
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from typing import Dict, Any, Tuple

from agents.base_agent import BaseAgent
from ppo.model import Actor, Critic
from ppo.replay_buffer import ReplayBuffer
from reward_shaping.shapers import DomainKnowledgeShaper

class PPOAgent(BaseAgent):
    """
    A Proximal Policy Optimization (PPO) agent for the Chef's Hat game.

    This agent implements the PPO algorithm with Generalized Advantage Estimation (GAE)
    and integrates a reward shaping module to handle the sparse reward problem.
    """

    def __init__(self, state_dim: int, action_dim: int, config: Dict[str, Any]):
        """
        Initializes the PPO agent.

        Args:
            state_dim (int): The dimensionality of the state space.
            action_dim (int): The number of possible actions.
            config (Dict[str, Any]): A dictionary of configuration parameters.
        """
        super().__init__()
        self.config = config
        self.lr = config["training"]["lr"]
        self.gamma = config["training"]["gamma"]
        self.ppo_epochs = config["training"]["ppo_epochs"]
        self.ppo_clip = config["training"]["ppo_clip"]
        self.entropy_coef = config["training"]["entropy_coef"]
        self.value_loss_coef = config["training"]["value_loss_coef"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.lr)

        self.buffer = ReplayBuffer(config["training"]["update_every_n_steps"], self.gamma, config["training"]["gae_lambda"], self.device)
        self.reward_shaper = DomainKnowledgeShaper(config["reward_shaping"])

        self.action_log_prob = None

    def request_action(self, observation: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """
        Requests an action from the agent based on the current observation.

        This method is called by the game environment at each step.

        Args:
            observation (Dict[str, Any]): The current environment observation.

        Returns:
            Tuple[int, Dict[str, Any]]: A tuple containing the selected action index
                                         and a dictionary for logging.
        """
        state_tensor = torch.FloatTensor(observation["observation"]).to(self.device)
        action_mask = torch.ByteTensor(observation["action_mask"]).to(self.device)

        with torch.no_grad():
            dist = self.actor(state_tensor, action_mask)
            action = dist.sample()
            self.action_log_prob = dist.log_prob(action).cpu().numpy()

        return action.item(), {"log_prob": self.action_log_prob}

    def update_buffer(self, step_info: Dict[str, Any]):
        """
        Adds a transition to the replay buffer and shapes the reward.

        Args:
            step_info (Dict[str, Any]): A dictionary containing all information about
                                       the last step (state, action, reward, etc.).
        """
        shaped_reward = self.reward_shaper.shape(
            step_info["observation"],
            step_info["reward"],
            step_info["done"],
            step_info["info"]
        )

        self.buffer.add(
            step_info["observation"]["observation"],
            step_info["action"],
            shaped_reward,
            step_info["done"],
            self.action_log_prob,
            step_info["observation"]["action_mask"]
        )

    def learn(self) -> Dict[str, float]:
        """
        Performs a PPO learning update using the data in the replay buffer.

        This involves calculating advantages, computing policy and value losses,
        and updating the Actor and Critic networks.

        Returns:
            Dict[str, float]: A dictionary containing the average policy loss,
                              value loss, and entropy for logging.
        """
        states, actions, rewards, dones, old_log_probs, action_masks = self.buffer.get()

        with torch.no_grad():
            last_state_value = self.critic(torch.FloatTensor(states[-1]).to(self.device)).cpu().numpy().flatten()
            advantages = self.buffer.calculate_advantages(rewards, dones, last_state_value)
            returns = advantages + self.critic(torch.FloatTensor(states).to(self.device)).detach().cpu().numpy().flatten()

        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        action_masks = torch.ByteTensor(action_masks).to(self.device)

        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0

        for _ in range(self.ppo_epochs):
            dist = self.actor(states, action_masks)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            state_values = self.critic(states).squeeze()

            # Policy Loss (PPO-Clip)
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.ppo_clip, 1 + self.ppo_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

            # Value Loss (MSE)
            value_loss = 0.5 * (state_values - returns).pow(2).mean()

            # Update Actor
            self.actor_optimizer.zero_grad()
            policy_loss.backward()
            clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()

            # Update Critic
            self.critic_optimizer.zero_grad()
            value_loss.backward()
            clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()

        self.buffer.clear()

        return {
            "policy_loss": total_policy_loss / self.ppo_epochs,
            "value_loss": total_value_loss / self.ppo_epochs,
            "entropy": total_entropy / self.ppo_epochs
        }

    def save_models(self, directory: str, name: str):
        """
        Saves the Actor and Critic model weights to a file.

        Args:
            directory (str): The directory to save the models in.
            name (str): The base name for the model files (e.g., 'final', 'best').
        """
        os.makedirs(directory, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(directory, f"actor_{name}.pt"))
        torch.save(self.critic.state_dict(), os.path.join(directory, f"critic_{name}.pt"))

    def load_models(self, directory: str, name: str):
        """
        Loads the Actor and Critic model weights from a file.

        Args:
            directory (str): The directory where the models are saved.
            name (str): The base name of the model files.
        """
        self.actor.load_state_dict(torch.load(os.path.join(directory, f"actor_{name}.pt")))
        self.critic.load_state_dict(torch.load(os.path.join(directory, f"critic_{name}.pt")))
