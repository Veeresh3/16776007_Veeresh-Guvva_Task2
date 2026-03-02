"""
This script performs a self-check on the project structure to ensure all
required files and directories are present for a valid submission.
"""

import os

# Define the expected project structure
EXPECTED_FILES = [
    "configs/config.yaml",
    "ppo/__init__.py",
    "ppo/model.py",
    "ppo/ppo_agent.py",
    "ppo/replay_buffer.py",
    "reward_shaping/__init__.py",
    "reward_shaping/shapers.py",
    "training/__init__.py",
    "training/trainer.py",
    "evaluation/__init__.py",
    "evaluation/evaluator.py",
    "utils/__init__.py",
    "utils/plotting.py",
    "utils/metrics.py",
    "run_train.py",
    "run_eval.py",
    "requirements.txt",
    "README.md",
    "scripts/self_check.py"
]

EXPECTED_DIRS = [
    "outputs"
]

def check_project_structure(base_dir="."):
    """
    Verifies that the project directory contains all expected files and folders.

    Args:
        base_dir (str): The root directory of the project to check.

    Returns:
        bool: True if the structure is valid, False otherwise.
    """
    print("--- Running Project Structure Self-Check ---")
    all_ok = True

    # Check for required files
    print("\nChecking for required files...")
    for file_path in EXPECTED_FILES:
        full_path = os.path.join(base_dir, file_path)
        if os.path.exists(full_path):
            print(f"  [OK] Found: {file_path}")
        else:
            print(f"  [FAIL] Missing: {file_path}")
            all_ok = False

    # Check for required directories
    print("\nChecking for required directories...")
    for dir_path in EXPECTED_DIRS:
        full_path = os.path.join(base_dir, dir_path)
        if os.path.isdir(full_path):
            print(f"  [OK] Found directory: {dir_path}")
        else:
            print(f"  [FAIL] Missing directory: {dir_path}")
            all_ok = False

    print("\n--- Self-Check Complete ---")
    if all_ok:
        print("\n[SUCCESS] Project structure is valid.")
    else:
        print("\n[FAILURE] Some files or directories are missing. Please review the list above.")
    
    return all_ok

if __name__ == "__main__":
    # Assume the script is run from the project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    check_project_structure(project_root)
