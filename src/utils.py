import random
import numpy as np
import yaml


def load_config(path: str) -> dict:
    """
    Charge un fichier YAML de configuration.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """
    Fixe toutes les graines de reproductibilité.
    """
    random.seed(seed)
    np.random.seed(seed)