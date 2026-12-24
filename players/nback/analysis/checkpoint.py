"""Locate the final leader using the completed run configuration."""
import json


def final_leader(directory):
    generations = json.loads((directory / "config.json").read_text())["generations"]
    return directory / f"leader_{generations:05d}.npz"
