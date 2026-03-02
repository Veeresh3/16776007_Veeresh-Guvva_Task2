"""
Main entry point for running the evaluation process.

This script loads the trained model for the reward-shaped agent and evaluates
it against a set of predefined opponents. It then generates summary plots
comparing the performance across these opponents.
"""

import os
import sys
import argparse

# Add ChefsHatGYM source to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'ChefsHatGYM', 'src')))

from evaluation.evaluator import Evaluator
from utils.plotting import plot_evaluation_results, plot_summary_results

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO agent for Chef's Hat.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to the configuration file.")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to the directory containing the trained model (e.g., outputs/ppo_variant3_shaped_.../models).")
    args = parser.parse_args()

    if not os.path.exists(args.model_dir):
        print(f"Error: Model directory not found at {args.model_dir}")
        return

    evaluator = Evaluator(config_path=args.config, model_path=args.model_dir)
    evaluator.evaluate()

    # Generate plots for each opponent evaluation
    for opponent_dir in os.listdir(evaluator.base_log_dir):
        full_path = os.path.join(evaluator.base_log_dir, opponent_dir)
        if os.path.isdir(full_path):
            plot_evaluation_results(full_path)
            
    # Generate final summary plots
    plot_summary_results(evaluator.base_log_dir)

    print("\nEvaluation complete. All plots generated.")

if __name__ == "__main__":
    main()
