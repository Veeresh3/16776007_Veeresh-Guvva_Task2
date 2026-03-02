"""
This module provides utility functions for generating plots from training and
evaluation logs. The plots are saved as image files and are crucial for
visualizing the agent's performance and learning progress.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_training_results(log_dir: str):
    """
    Generates and saves plots for training performance.

    This includes:
    - Reward curve (average score over time)
    - Win rate curve
    - Position distribution histogram

    Args:
        log_dir (str): The directory containing the training_log.csv file.
    """
    log_file = os.path.join(log_dir, "training_log.csv")
    if not os.path.exists(log_file):
        print(f"Warning: Training log file not found at {log_file}")
        return

    df = pd.read_csv(log_file)
    plot_output_dir = os.path.join(log_dir, "plots")
    os.makedirs(plot_output_dir, exist_ok=True)

    sns.set_style("whitegrid")

    # 1. Reward Curve
    plt.figure(figsize=(12, 6))
    df["avg_score_smoothed"] = df["score"].rolling(window=50, min_periods=1).mean()
    sns.lineplot(data=df, x="match", y="avg_score_smoothed", label="Smoothed Average Score")
    plt.title("PPO Agent Training: Average Score Progression")
    plt.xlabel("Match Number")
    plt.ylabel("Average Score (50-match rolling window)")
    plt.legend()
    plt.savefig(os.path.join(plot_output_dir, "reward_curve.png"))
    plt.close()

    # 2. Win Rate Curve
    plt.figure(figsize=(12, 6))
    df["win"] = (df["position"] == 1).astype(int)
    df["win_rate"] = df["win"].expanding().mean()
    sns.lineplot(data=df, x="match", y="win_rate", label="Cumulative Win Rate")
    plt.title("PPO Agent Training: Cumulative Win Rate")
    plt.xlabel("Match Number")
    plt.ylabel("Win Rate")
    plt.axhline(y=0.25, color='r', linestyle='--', label="Random Baseline (25%)")
    plt.legend()
    plt.savefig(os.path.join(plot_output_dir, "win_rate.png"))
    plt.close()

    # 3. Position Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="position", bins=4, discrete=True, stat="probability")
    plt.title("Final Position Distribution (Training)")
    plt.xlabel("Final Position")
    plt.ylabel("Probability")
    plt.xticks([1, 2, 3, 4])
    plt.savefig(os.path.join(plot_output_dir, "position_distribution.png"))
    plt.close()

    print(f"Training plots saved to {plot_output_dir}")

def plot_evaluation_results(eval_log_dir: str):
    """
    Generates and saves plots for evaluation performance.

    Args:
        eval_log_dir (str): The directory containing evaluation logs for one opponent.
    """
    log_file = os.path.join(eval_log_dir, "evaluation_log.csv")
    if not os.path.exists(log_file):
        return

    df = pd.read_csv(log_file)
    plot_output_dir = os.path.join(eval_log_dir, "plots")
    os.makedirs(plot_output_dir, exist_ok=True)

    # Position Histogram
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="position", bins=4, discrete=True, stat="probability", color="skyblue")
    plt.title(f"Evaluation: Position Distribution vs {os.path.basename(eval_log_dir).replace('vs_', '')}")
    plt.xlabel("Final Position")
    plt.ylabel("Frequency")
    plt.xticks([1, 2, 3, 4])
    plt.savefig(os.path.join(plot_output_dir, "position_histogram.png"))
    plt.close()

def plot_summary_results(base_eval_dir: str):
    """
    Generates summary plots comparing performance against all opponents.

    Args:
        base_eval_dir (str): The base directory containing all evaluation sub-folders.
    """
    summary_data = []
    for opponent_dir in os.listdir(base_eval_dir):
        log_file = os.path.join(base_eval_dir, opponent_dir, "evaluation_log.csv")
        if os.path.exists(log_file):
            df = pd.read_csv(log_file)
            win_rate = (df["position"] == 1).mean()
            avg_score = df["score"].mean()
            opponent_name = opponent_dir.replace("vs_", "")
            summary_data.append({"Opponent": opponent_name, "Win Rate": win_rate, "Average Score": avg_score})

    if not summary_data:
        return

    summary_df = pd.DataFrame(summary_data)
    plot_output_dir = os.path.join(base_eval_dir, "summary_plots")
    os.makedirs(plot_output_dir, exist_ok=True)

    # Win Rate Comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(data=summary_df, x="Opponent", y="Win Rate", palette="viridis")
    plt.title("Evaluation Summary: Win Rate vs. Opponents")
    plt.ylabel("Win Rate")
    plt.axhline(y=0.25, color='r', linestyle='--', label="Random Baseline")
    plt.legend()
    plt.savefig(os.path.join(plot_output_dir, "comparison_win_rate.png"))
    plt.close()

    print(f"Summary plots saved to {plot_output_dir}")
