"""Select the default experiment seed without traversing other seed folders."""

import os


def resolve_results_dir(results_dir):
    """Use seed 42 for a grouped root, or keep a flat or explicit seed path."""
    default_seed_dir = os.path.join(results_dir, "seed_42")
    if os.path.isdir(default_seed_dir):
        return default_seed_dir
    return os.fspath(results_dir)
