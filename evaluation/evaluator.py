"""
This module handles the evaluation of a trained PPO agent.

It loads a saved agent model and runs it against a series of specified opponents
(e.g., Random, Heuristic) to assess its performance and generalization capabilities.
The results are logged to a CSV file for later analysis.
"""

import os
import yaml
import torch
import numpy as np
import pandas as pd
from datetime import datetime

from rooms.room import Room
from agents.random_agent import RandomAgent
from agents.heuristic_agent_v1 import HeuristicAgentV1
from agents.heuristic_agent_v2 import HeuristicAgentV2
from ppo.ppo_agent import PPOAgent
from utils.metrics import log_evaluation_data

class Evaluator:
    """
    Manages the evaluation pipeline for a trained PPO agent.
    """

    def __init__(self, config_path: str, model_path: str):
        """
        Initializes the Evaluator.

        Args:
            config_path (str): Path to the YAML configuration file.
            model_path (str): Path to the directory containing the saved model weights.
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.model_path = model_path
        self.setup_logging()

        # Agent setup
        self.state_dim = 28
        self.action_dim = 200
        self.ppo_agent = PPOAgent(self.state_dim, self.action_dim, self.config)
        self.ppo_agent.load_models(self.model_path, "final")
        self.ppo_agent.actor.eval()  # Set to evaluation mode
        self.ppo_agent.critic.eval() # Set to evaluation mode

    def setup_logging(self):
        """
        Creates directories for logging evaluation results.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_log_dir = os.path.join(self.config["logging"]["log_dir"], f"evaluation_{timestamp}")
        os.makedirs(self.base_log_dir, exist_ok=True)

    def evaluate(self):
        """
        Runs the evaluation loop against all opponents specified in the config.
        """
        opponents_to_test = self.config["evaluation"]["opponents"]
        num_matches = self.config["evaluation"]["matches"]

        opponent_map = {
            "Random": RandomAgent,
            "Heuristic_V1": HeuristicAgentV1,
            "Heuristic_V2": HeuristicAgentV2
        }

        for opponent_name in opponents_to_test:
            if opponent_name not in opponent_map:
                print(f"Warning: Opponent '{opponent_name}' not recognized. Skipping.")
                continue

            print(f"--- Evaluating against {opponent_name} for {num_matches} matches ---")
            opponent_class = opponent_map[opponent_name]
            
            # Setup logging for this opponent
            opponent_log_dir = os.path.join(self.base_log_dir, f"vs_{opponent_name}")
            os.makedirs(opponent_log_dir, exist_ok=True)
            log_file = os.path.join(opponent_log_dir, "evaluation_log.csv")

            all_scores = []
            all_positions = []

            for match in range(1, num_matches + 1):
                room = Room(game_type="classic", n_players=4, verbose=False)
                room.connect_player(self.ppo_agent, "PPO Agent")
                for i in range(3):
                    room.connect_player(opponent_class(), f"{opponent_name} {i+1}")
                
                match_info = room.run_game()
                
                final_scores = match_info["final_scores"]
                ppo_score = final_scores.get("PPO Agent", 0)
                ppo_position = sorted(final_scores, key=final_scores.get, reverse=True).index("PPO Agent") + 1

                all_scores.append(ppo_score)
                all_positions.append(ppo_position)

                log_evaluation_data(log_file, match, ppo_score, ppo_position)

                if match % 20 == 0:
                    print(f"  Match {match}/{num_matches} completed.")
            
            # Log summary for this opponent
            avg_score = np.mean(all_scores)
            win_rate = (np.array(all_positions) == 1).mean()
            print(f"  Results vs {opponent_name}: Avg Score = {avg_score:.2f}, Win Rate = {win_rate:.2%}")

        print(f"\nEvaluation complete. Logs saved in: {self.base_log_dir}")
