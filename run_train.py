"""
Main entry point for running the training process.

This script sets up two trainers: one for a baseline agent (with reward shaping
disabled) and one for the variant agent (with reward shaping enabled). It then
runs the training for both and generates the final plots comparing them.
"""

import os
import sys
import argparse

# Add ChefsHatGYM source to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'ChefsHatGYM', 'src')))

from training.trainer import Trainer
from utils.plotting import plot_training_results

def main():
    parser = argparse.ArgumentParser(description="Train PPO agents for Chef's Hat.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to the configuration file.")
    args = parser.parse_args()

    # --- Train Baseline Agent ---
    print("--- Starting Training for Baseline Agent ---")
    baseline_trainer = Trainer(config_path=args.config, agent_type="baseline")
    baseline_trainer.train()
    plot_training_results(baseline_trainer.log_dir)

    # --- Train Shaped Agent ---
    print("\n--- Starting Training for Shaped Reward Agent ---")
    shaped_trainer = Trainer(config_path=args.config, agent_type="shaped")
    shaped_trainer.train()
    plot_training_results(shaped_trainer.log_dir)

    print("\nAll training complete. Plots generated.")

if __name__ == "__main__":
    main()
