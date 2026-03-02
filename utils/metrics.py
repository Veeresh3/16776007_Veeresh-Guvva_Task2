"""
This module provides utility functions for logging performance metrics to CSV files.
"""

import os
import pandas as pd

def log_training_data(log_file: str, match: int, score: float, position: int, steps: int):
    """
    Logs the results of a single training match to a CSV file.

    Args:
        log_file (str): Path to the CSV log file.
        match (int): The current match number.
        score (float): The agent's score in the match.
        position (int): The agent's final position (1-4).
        steps (int): The number of steps in the match.
    """
    header = not os.path.exists(log_file)
    log_df = pd.DataFrame([{"match": match, "score": score, "position": position, "steps": steps}])
    log_df.to_csv(log_file, mode='a', header=header, index=False)

def log_evaluation_data(log_file: str, match: int, score: float, position: int):
    """
    Logs the results of a single evaluation match to a CSV file.

    Args:
        log_file (str): Path to the CSV log file.
        match (int): The current match number.
        score (float): The agent's score in the match.
        position (int): The agent's final position (1-4).
    """
    header = not os.path.exists(log_file)
    log_df = pd.DataFrame([{"match": match, "score": score, "position": position}])
    log_df.to_csv(log_file, mode='a', header=header, index=False)
