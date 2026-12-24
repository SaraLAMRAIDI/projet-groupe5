# Projet 5 — Optimisation Multi-Agents (Banc d'Essai)

## Présentation

Projet réalisé dans le cadre du module Théorie des jeux et systèmes multi-agents à l'ENSA de Safi, Université Cadi Ayyad.

L'objectif est de comparer quatre métaheuristiques d'optimisation et de permettre leur utilisation en langage naturel à travers un agent intelligent LangChain connecté à un modèle de langage local via Ollama.

## Équipe du projet

| Membre | Responsabilité |
|---|---|
| Abdelhaq — Membre A | Chef de projet, théorie et modélisation |
| Leila Khezaz — Membre B | Quant/Python, algorithmes et benchmarks |
| Sara Lamraidi — Membre C | Développement Agent IA et intégration LangChain |
| Douniya — Membre D | Tests et expérimentations |

## Algorithmes étudiés

- PSO : Particle Swarm Optimization.
- ACO : Ant Colony Optimization.
- CLONALG : Clonal Selection Algorithm.
- GA : Genetic Algorithm.

## Problèmes d'optimisation

- Sphere.
- Rastrigin.
- Rosenbrock.
- Problème du voyageur de commerce (TSP).

## Structure du dépôt

    projet-groupe5/
    ├── src/
    │   ├── optim_core.py
    │   ├── algos.py
    │   ├── optimizers.py
    │   ├── fitness_functions.py
    │   ├── agent_tp_sma.py
    │   ├── tools_optimisation.py
    │   ├── agent_optimisation.py
    │   └── plots.py
    ├── tests/
    │   ├── test_agent.py
    │   ├── test_hors_ligne.py
    │   └── test_quant.py
    ├── tests_b/
    │   ├── test_algos.py
    │   ├── test_optim_core.py
    │   └── test_plots_and_s4.py
    ├── notebooks/
    │   ├── notebook_s2.ipynb
    │   └── 02_outils_agent.ipynb
    ├── docs/
    │   ├── figures_s5/
    │   ├── HANDOFF_NOTES.md
    │   ├── format_json_outils.md
    │   ├── traces_agent_s4.md
    │   └── evaluation_agent_s5.md
    ├── build_and_run_notebook.py
    ├── generate_s5_plots.py
    ├── pytest.ini
    ├── requirements.txt
    └── README.md

## Installation

Prérequis :

- Python 3.10 ou environnement compatible.
- Ollama.
- Modèle llama3.1.
- Git.

Depuis la racine du projet, créer un environnement virtuel :

    py -m venv .venv

Installer les dépendances sous Windows :

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Télécharger le modèle local :

    ollama pull llama3.1

Vérifier les modèles disponibles :

    ollama list

## Exécution des tests

Depuis la racine du projet :

    cd src
    ..\.venv\Scripts\python.exe -m pytest ..\tests ..\tests_b -v

Dernier résultat global confirmé en S6 dans l'environnement Python initial :

    61 passed, 1 warning in 53.50s

Les tests couvrent les fonctions objectives, les algorithmes, les budgets d'évaluations, la reproductibilité, les outils LangChain, les graphiques et l'intégration de l'agent avec un faux modèle.

L'avertissement observé concerne une dépréciation dans la bibliothèque anyio.

## Lancement de l'agent intelligent

Depuis le dossier src :

    ..\.venv\Scripts\python.exe agent_optimisation.py

En cas de mémoire insuffisante, un modèle plus léger compatible avec les appels d'outils peut être utilisé :

    ollama pull qwen2.5:3b
    $env:OLLAMA_MODEL = "qwen2.5:3b"
    ..\.venv\Scripts\python.exe agent_optimisation.py

Le changement de modèle peut affecter la qualité des réponses, mais pas les calculs Python lorsque les paramètres transmis sont identiques.

## Outils LangChain

| Outil | Fonctionnalité |
|---|---|
| optimiser | Optimisation d'une fonction continue |
| comparer_optimiseurs | Comparaison des quatre algorithmes continus |
| optimiser_tsp | Résolution et comparaison des algorithmes TSP |
| mann_whitney_optimiseurs | Comparaison statistique de deux algorithmes |

## Exemples de questions

- Optimise Sphere en dimension 2 avec PSO, un budget de 500 évaluations et une graine égale à 0.
- Compare GA, PSO, ACO et CLONALG sur Rastrigin en dimension 10 avec un budget de 3000 évaluations et 10 graines.
- Compare GA_TSP et ACO_TSP sur 20 villes avec un budget de 500 évaluations, 3 graines et une graine d'instance égale à 42.
- Compare PSO et GA avec le test de Mann-Whitney sur Sphere en dimension 2 avec 1000 évaluations et 5 graines.

Pour quitter l'agent, saisir quitter.

## Sécurité et contrôle des paramètres

Les outils utilisent exclusivement des fonctions objectives prédéfinies.

Les limites maximales sont :

| Paramètre | Limite |
|---|---:|
| Budget par exécution | 20000 |
| Nombre de graines | 30 |
| Dimension | 50 |
| Nombre de villes | 100 |

L'exécution de fonctions Python arbitraires n'est pas autorisée.

Les entrées invalides sont contrôlées et les erreurs sont retournées sous forme structurée.

## Protocole expérimental

Les comparaisons utilisent un budget identique pour les algorithmes et plusieurs graines aléatoires.

Les indicateurs étudiés sont :

- Moyenne.
- Médiane.
- Pire valeur.
- Écart-type.
- Courbes de convergence.
- Test de Mann-Whitney.
- Sensibilité aux hyperparamètres.

Les graphiques expérimentaux sont disponibles dans docs/figures_s5/.

## Résultats expérimentaux

Sur Rastrigin en dimension 10, avec 3000 évaluations par exécution et 10 graines :

| Algorithme | Moyenne | Médiane | Écart-type |
|---|---:|---:|---:|
| GA | 8,4329 | 8,4395 | 3,3923 |
| PSO | 12,7691 | 11,8475 | 4,9147 |
| CLONALG | 33,3648 | 33,0141 | 6,3762 |
| ACO | 53,7458 | 53,1828 | 5,2468 |

GA obtient la meilleure médiane dans les conditions expérimentales étudiées.

L'agent LangChain restitue correctement ces résultats lorsque les paramètres expérimentaux sont explicitement indiqués.

## Limites

- Consommation de mémoire du modèle local llama3.1.
- Sensibilité des réponses à la formulation des questions.
- Risque d'interprétation excessive des résultats par le LLM.
- Gestion des paramètres manquants à améliorer.
- Validation statistique complémentaire sur Rastrigin à finaliser.

## Documentation

- docs/HANDOFF_NOTES.md : documentation du noyau algorithmique.
- docs/format_json_outils.md : contrats JSON des outils.
- docs/traces_agent_s4.md : validation de l'intégration LangChain.
- docs/evaluation_agent_s5.md : évaluation expérimentale de l'agent.

## Technologies

Python, NumPy, SciPy, Pandas, Matplotlib, LangChain, Ollama, Pytest, Jupyter et GitHub.

Année universitaire 2026–2027 — Groupe 5.