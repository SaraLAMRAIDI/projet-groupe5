# Format JSON de sortie des outils

Regles : dict simple, valeurs float/int/str/list, aucun type NumPy.
En cas d'entree invalide : {"erreur": "<message>"}.

## optimiser
{"algo": "PSO", "fonction": "rastrigin", "dim": 5, "budget": 5000,
 "seed": 0, "meilleure_valeur": 0.0}

## comparer_optimiseurs
{"fonction": "rastrigin", "dim": 5, "budget": 5000, "nb_graines": 10,
 "resultats": {"GA": {"moyenne": .., "mediane": .., "pire": .., "ecart_type": ..},
               "PSO": {...}, "ACO": {...}, "CLONALG": {...}}}

## optimiser_tsp
{"nb_villes": 20, "budget": 5000, "seed": 0, "longueur": .., "tour": [0, 5, 3, ...]}

## Plafonds
budget <= 20000, nb_graines <= 30, dim <= 50, nb_villes <= 100

## mann_whitney_optimiseurs

Compare deux algorithmes avec le test de Mann-Whitney.

Exemple illustratif de sortie JSON :

```json
{
    "algo_a": "PSO",
    "algo_b": "GA",
    "mediane_a": 0.25,
    "mediane_b": 0.48,
    "p_value": 0.03,
    "significatif": true
}
```

La différence est considérée comme statistiquement
significative lorsque p_value < 0.05.