# Activité pratique n°6 : fine-tuning LoRA d'un LLM

Adaptation de `Qwen/Qwen2.5-1.5B-Instruct` à la classification de tâches.
À partir d'une description en texte libre, le modèle produit un JSON :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

## Structure

| Fichier | Rôle |
|---|---|
| `commun.py` | Configuration et évaluation partagées |
| `01_evaluation_base.py` | Évaluation du modèle de base |
| `02_entrainement_lora.py` | Entraînement LoRA et sauvegarde de l'adaptateur |
| `03_evaluation_adapte.py` | Rechargement, évaluation et comparaison |
| `04_fusion.py` | Fusion, sauvegarde et vérification |
| `colab.ipynb` | Exécution sur Google Colab (GPU T4) |
| `data/` | 24 exemples d'entraînement, 7 de validation |
| `resultats/` | Scores, réponses, comparaison et courbe de loss |

## Exécution

```bash
pip install -r requirements.txt
python 01_evaluation_base.py
python 02_entrainement_lora.py
python 03_evaluation_adapte.py
python 04_fusion.py
```

## Configuration

LoRA : `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`.
Entraînement : 5 epochs, batch 4, accumulation 2, learning rate 2e-4.

## Critères d'évaluation

JSON valide, `categorie`, `priorite`, `bloquant` et correspondance exacte des trois champs.

## Limites

La validation ne contient que 7 exemples (un exemple pèse environ 14 points).
Elle sert aussi à choisir le meilleur checkpoint : les scores après fine-tuning sont
donc probablement un peu optimistes.

Les poids (adaptateur et modèle fusionné) ne sont pas versionnés à cause de leur taille.
