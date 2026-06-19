# 1. Commande de creation de l’environnement a partir du fichier YAML

```
mamba env create -f environment.yml
```
# 2. Commande d’activation de l’environnement :
```
mamba activate air_quality_stability

```

# 3. Commande d'execution du pipline avec les tests
```
python -m pytest && python -m src.main
```
