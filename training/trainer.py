"""
This module orchestrates the training process for the PPO agent.

It sets up the game environment (Room), connects the PPO agent and other dummy
agents, and runs the training loop for a specified number of matches. It handles
the interaction between the agent and the environment and triggers the agent's
learning updates.
"""

import os
import yaml
import torch
import numpy as np
import pandas as pd
from datetime import datetime

from rooms.room import Room
from agents.random_agent import RandomAgent
from ppo.ppo_agent import PPOAgent
from utils.metrics import log_training_data

class Trainer:
    """
    Manages the entire training pipeline for the PPO agent.
    """

    def __init__(self, config_path: str, agent_type: str = "baseline"):
        """
        Initializes the Trainer.

        Args:
            config_path (str): Path to the YAML configuration file.
            agent_type (str): The type of agent to train ('baseline' or 'shaped').
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.agent_type = agent_type
        self.setup_logging()
        
        # Set random seed for reproducibility
        seed = self.config["training"]["seed"]
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Environment and Agent setup
        self.state_dim = 28  # 17 hand + 11 board
        self.action_dim = 200
        self.ppo_agent = PPOAgent(self.state_dim, self.action_dim, self.config)
        
        if self.agent_type == "baseline":
            self.ppo_agent.reward_shaper.config["use_shaping"] = False

    def setup_logging(self):
        """
        Creates directories and files for logging training progress.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"ppo_variant3_{self.agent_type}_{timestamp}"
        self.log_dir = os.path.join(self.config["logging"]["log_dir"], run_name)
        self.model_dir = os.path.join(self.log_dir, "models")
        self.log_file = os.path.join(self.log_dir, "training_log.csv")
        os.makedirs(self.model_dir, exist_ok=True)

    def train(self):
        """
        Executes the main training loop.
        """
        print(f"Starting training for {self.agent_type} agent...")
        print(f"Logging to: {self.log_dir}")

        training_config = self.config["training"]
        num_matches = training_config["matches"]
        log_interval = self.config["logging"]["log_interval"]

        for match in range(1, num_matches + 1):
            # Setup the game room for each match
            room = Room(game_type="classic", n_players=4, verbose=False)
            
            # Connect agents
            room.connect_player(self.ppo_agent, "PPO Agent")
            for i in range(3):
                room.connect_player(RandomAgent(), f"Random Agent {i+1}")

            # Run the match
            match_info = room.run_game()

            # Process results and update agent
            self.process_match_results(match_info, match)

            if self.ppo_agent.buffer.is_full():
                loss_info = self.ppo_agent.learn()
                print(f"Match {match}/{num_matches} - Agent Updated. Policy Loss: {loss_info['policy_loss']:.4f}, Value Loss: {loss_info['value_loss']:.4f}")
            
            if match % log_interval == 0:
                print(f"Match {match}/{num_matches} completed.")

        # Save final model
        self.ppo_agent.save_models(self.model_dir, "final")
        print("Training complete. Final model saved.")

    def process_match_results(self, match_info: Dict[str, Any], match_num: int):
        """
        Processes the results of a single match, updates the agent's buffer,
        and logs the data.

        Args:
            match_info (Dict[str, Any]): The information returned by the Room after a match.
            match_num (int): The current match number.
        """
        # This is a simplified way to get the agent's experience from the room's log
        # A more robust implementation would use a dedicated callback system
        for step in match_info["game_log"]:
            if step["player"] == "PPO Agent":
                self.ppo_agent.update_buffer(step)
        
        # Log data
        final_scores = match_info["final_scores"]
        ppo_score = final_scores.get("PPO Agent", 0)
        ppo_position = sorted(final_scores, key=final_scores.get, reverse=True).index("PPO Agent") + 1
        
        log_training_data(self.log_file, match_num, ppo_score, ppo_position, len(match_info["game_log"])) "]))
