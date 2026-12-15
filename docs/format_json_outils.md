
# Format JSON de sortie des outils LangChain

Projet 5 — Optimisation multi-agents
Membre C — Développeur Agent
Semaine 3

## 1. Règles générales

- Les outils acceptent uniquement les noms des fonctions autorisées.
- Aucun code Python arbitraire n'est exécuté.
- Les résultats sont sérialisables en JSON.
- Aucun type NumPy n'est retourné directement.
- Les paramètres sont validés avant les calculs.
- Les ressources utilisées sont plafonnées.

En cas de paramètre métier invalide :

```json
{
    "erreur": "Message explicatif"
}
```

## 2. Outil optimiser

Exécute un algorithme continu sur une fonction test.

Algorithmes autorisés : PSO, ACO, CLONALG, GA.

Fonctions autorisées : sphere, rastrigin, rosenbrock.

### Entrée

```json
{
    "algo": "PSO",
    "fonction": "sphere",
    "dim": 2,
    "budget": 500,
    "seed": 0
}
```

### Sortie

```json
{
    "algo": "PSO",
    "fonction": "sphere",
    "dim": 2,
    "budget": 500,
    "seed": 0,
    "meilleure_valeur": 4.247804595128252
}
```

## 3. Outil comparer_optimiseurs

Compare les quatre algorithmes continus avec un budget
identique et les mêmes graines.

### Entrée

```json
{
    "fonction": "rastrigin",
    "dim": 5,
    "budget": 1000,
    "nb_graines": 3
}
```

### Sortie

```json
{
    "fonction": "rastrigin",
    "dim": 5,
    "budget": 1000,
    "nb_graines": 3,
    "resultats": {
        "GA": {
            "moyenne": 2.5443819745546605,
            "mediane": 2.1198747552965003,
            "pire": 4.333865202865823,
            "ecart_type": 1.3223232218207843
        },
        "PSO": {
            "moyenne": 8.471842223769018,
            "mediane": 4.692095755924157,
            "pire": 16.430907230580935,
            "ecart_type": 5.6302724207033235
        },
        "ACO": {
            "moyenne": 16.03562460303405,
            "mediane": 16.94794073660195,
            "pire": 17.684865593943364,
            "ecart_type": 1.8361092447186407
        },
        "CLONALG": {
            "moyenne": 13.462903955266519,
            "mediane": 10.521980520377689,
            "pire": 20.11273441789779,
            "ecart_type": 4.712581287435242
        }
    }
}
```

Une fitness plus faible indique un meilleur résultat.

## 4. Outil optimiser_tsp

Résout un problème TSP avec GA_TSP ou ACO_TSP.

Paramètres facultatifs :

- seed : 42 par défaut.
- algo : GA_TSP par défaut.
- comparer : false par défaut.
- nb_graines : 10 par défaut.

### 4.1. Optimisation simple

Entrée :

```json
{
    "nb_villes": 20,
    "budget": 500,
    "seed": 42,
    "algo": "ACO_TSP"
}
```

Sortie :

```json
{
    "algo": "ACO_TSP",
    "nb_villes": 20,
    "budget": 500,
    "seed": 42,
    "longueur": 341.5783254897752,
    "tour": [
        19, 14, 2, 5, 6, 3, 15, 11, 1, 9,
        0, 10, 12, 8, 13, 17, 7, 16, 4, 18
    ],
    "nb_evaluations": 500
}
```

### 4.2. Mode comparaison

Compare GA_TSP et ACO_TSP sur une instance fixe,
avec le plus proche voisin comme référence.

Entrée :

```json
{
    "nb_villes": 20,
    "budget": 500,
    "seed": 42,
    "comparer": true,
    "nb_graines": 3
}
```

Sortie :

```json
{
    "nb_villes": 20,
    "budget": 500,
    "nb_graines": 3,
    "seed_instance": 42,
    "reference_plus_proche_voisin": 403.3091392274426,
    "resultats": {
        "GA_TSP": {
            "moyenne": 627.6246820795558,
            "mediane": 644.9990747176092,
            "pire": 661.9884579544732,
            "ecart_type": 37.236078799104746
        },
        "ACO_TSP": {
            "moyenne": 341.5783254897751,
            "mediane": 341.5783254897751,
            "pire": 341.5783254897752,
            "ecart_type": 3.2818563180946156e-14
        }
    }
}
```

Le plus proche voisin constitue une référence déterministe.

Une longueur de tour plus faible indique un meilleur résultat.

## 5. Outil mann_whitney_optimiseurs

Compare deux algorithmes avec le test statistique
bilatéral de Mann-Whitney.

### Entrée

```json
{
    "fonction": "sphere",
    "dim": 2,
    "budget": 1000,
    "nb_graines": 5,
    "algo_a": "PSO",
    "algo_b": "GA"
}
```

### Sortie

```json
{
    "algo_a": "PSO",
    "algo_b": "GA",
    "mediane_a": 0.01947944569370656,
    "mediane_b": 1.2868030516305247e-08,
    "u_stat": 25.0,
    "p_value": 0.007936507936507936,
    "significatif": true
}
```

La différence est considérée comme statistiquement
significative lorsque p_value < 0.05.

Les médianes permettent d'identifier l'algorithme
obtenant les meilleures valeurs dans cette expérience.

Une différence non significative ne prouve pas
l'équivalence des deux algorithmes.

## 6. Plafonds et validation

| Paramètre | Minimum | Maximum |
|---|---:|---:|
| budget | 1 | 20000 |
| dim | 1 | 50 |
| nb_graines | 1 | 30 |
| nb_villes | 2 | 100 |

Contraintes supplémentaires :

- Rosenbrock exige une dimension supérieure ou égale à 2.
- Les graines doivent être positives ou nulles.
- Les noms de fonctions et d'algorithmes doivent être autorisés.
- Les valeurs supérieures aux plafonds sont limitées.
- Les paramètres métier invalides retournent une erreur JSON.

Exemple :

```json
{
    "erreur": "La dimension doit etre positive"
}
```

## 7. Validation hors ligne

Les quatre outils ont été testés avec invoke(),
sans utilisation d'un modèle de langage.

Résultats pytest :

- tests/test_hors_ligne.py : 14 tests réussis.
- Dossier tests : 18 tests réussis.
- Aucun échec.
- Un avertissement non bloquant.

Les résultats numériques présentés dans ce document
proviennent de tests techniques de S3.

Ils ne remplacent pas les expériences du protocole S5.
