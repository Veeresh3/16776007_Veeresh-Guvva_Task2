"""
This module defines the reward shaping logic for the PPO agent.

Reward shaping is a technique to provide intermediate, dense rewards to an agent
to guide its learning process, especially in environments with sparse or delayed
final rewards. This is crucial in Chef's Hat, where the only true reward is the
final match score.

The `BaseRewardShaper` class provides an interface for all reward shapers.
The `DomainKnowledgeShaper` implements specific heuristics based on game rules
and expert knowledge to encourage desirable behaviors.
"""

from typing import Dict, Any

class BaseRewardShaper:
    """Abstract base class for a reward shaper."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initializes the reward shaper.

        Args:
            config (Dict[str, Any]): A dictionary containing configuration parameters
                                      for reward shaping, typically loaded from a YAML file.
        """
        self.config = config

    def shape(self, observation: Dict[str, Any], reward: float, done: bool, info: Dict[str, Any]) -> float:
        """
        Calculates the shaped reward for a given step.

        This method should be overridden by subclasses to implement specific shaping logic.

        Args:
            observation (Dict[str, Any]): The environment observation.
            reward (float): The original reward from the environment.
            done (bool): Whether the episode has ended.
            info (Dict[str, Any]): Additional information from the environment step.

        Returns:
            float: The shaped reward.
        """
        raise NotImplementedError("Subclasses must implement the 'shape' method.")

class DomainKnowledgeShaper(BaseRewardShaper):
    """
    A reward shaper that uses domain knowledge of Chef's Hat to create dense rewards.

    This shaper applies the following heuristics:
    - High Card Penalty: Penalizes the agent for holding onto high-value cards (e.g., 10s)
      as they are risky and can lead to negative scores.
    - Card Play Bonus: Rewards the agent for successfully playing a card, encouraging
      active participation and trick-taking.
    - Hand Strength Bonus: Provides a small reward for having a relatively strong hand,
      which is a good indicator of future success.
    """

    def shape(self, observation: Dict[str, Any], reward: float, done: bool, info: Dict[str, Any]) -> float:
        """
        Applies domain-specific heuristics to shape the reward.

        Args:
            observation (Dict[str, Any]): The environment observation, including the player's hand.
            reward (float): The original reward from the environment.
            done (bool): Whether the episode has ended.
            info (Dict[str, Any]): Additional information, such as the action taken.

        Returns:
            float: The final shaped reward, combining the original reward with heuristic bonuses/penalties.
        """
        shaped_reward = reward

        if not self.config.get("use_shaping", False) or done:
            return shaped_reward # Return original reward if shaping is off or match is over

        # 1. High Card Penalty: Penalize for holding 10s
        player_hand = observation.get("player_hand", [])
        high_card_penalty = self.config.get("high_card_penalty", -0.05)
        num_tens = sum(1 for card in player_hand if card["value"] == 10)
        shaped_reward += num_tens * high_card_penalty

        # 2. Card Play Bonus: Reward for playing a card (if info is available)
        if info.get("action_type") == "PLAY":
            card_play_bonus = self.config.get("card_play_bonus", 0.02)
            shaped_reward += card_play_bonus

        # 3. Hand Strength Bonus: A simple heuristic for hand quality
        hand_strength_bonus = self.config.get("hand_strength_bonus", 0.01)
        # A simple proxy: reward for having fewer high cards and more low cards
        hand_value = sum(card["value"] for card in player_hand)
        # Normalize and apply bonus (this is a very simple heuristic)
        if hand_value < 50: # Arbitrary threshold for a "good" hand
            shaped_reward += hand_strength_bonus

        return shaped_reward
