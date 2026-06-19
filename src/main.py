import sys
import os
import matplotlib

# 1️pyth Basculement de Matplotlib vers le backend non-interactif
# DOIT être fait AVANT tout import de pyplot
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from src.utils import load_config, set_seed


def main():
    # 2️ Chargement de la configuration YAML
    config_path = os.path.join("configs", "config.yml")
    config = load_config(config_path)

    # 3 Fixation universelle des graines pour la reproductibilité
    set_seed(config["project"]["random_seed"])

    print("[RUN] Execution du pipeline scientifique...")

    # Le reste du pipeline (prétraitement, apprentissage, évaluation, etc.)
    # ...


if __name__ == "__main__":
    main()