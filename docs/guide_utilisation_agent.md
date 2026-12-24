# Guide d'utilisation de l'agent d'optimisation

## 1. Objectif

L'agent permet d'interroger les algorithmes d'optimisation en langage naturel sans écrire directement de code Python.

Il utilise LangChain pour sélectionner les outils et Ollama pour exécuter le modèle de langage local.

## 2. Architecture

Utilisateur → Validation des entrées → Agent LangChain → Outils d'optimisation → Noyau algorithmique Python → Résultats JSON → Réponse en langage naturel.

Les calculs numériques sont réalisés par les algorithmes Python et non par le modèle de langage.

## 3. Démarrage

Depuis la racine du projet :

    cd src
    ..\.venv\Scripts\python.exe agent_optimisation.py

Le modèle utilisé par défaut est llama3.1.

## 4. Scénarios de démonstration

### Scénario 1 — Optimisation simple

Question :

« Optimise Sphere en dimension 2 avec PSO, un budget de 500 évaluations et une graine égale à 0. »

Outil attendu : optimiser.

Résultat de référence : 4,247804595128252.

### Scénario 2 — Comparaison des algorithmes

Question :

« Compare GA, PSO, ACO et CLONALG sur Rastrigin en dimension 10 avec un budget de 3000 évaluations par exécution et 10 graines. Quel est le meilleur selon la médiane ? »

Outil attendu : comparer_optimiseurs.

Résultat de référence : GA, avec une médiane de 8,439457818278434.

### Scénario 3 — Optimisation combinatoire TSP

Question :

« Compare GA_TSP et ACO_TSP sur 20 villes avec un budget de 500 évaluations par exécution, 3 graines et une graine d'instance égale à 42. Compare également avec le plus proche voisin. »

Outil attendu : optimiser_tsp.

Résultats de référence :

- GA_TSP : médiane de 644,9991.
- ACO_TSP : médiane de 341,5783.
- Plus proche voisin : longueur de 403,3091.

ACO_TSP obtient la meilleure longueur médiane dans cette expérience.

### Scénario 4 — Comparaison statistique

Question :

« Compare PSO et GA avec le test de Mann-Whitney sur Sphere en dimension 2, avec un budget de 1000 évaluations et 5 graines. La différence est-elle significative au seuil de 5 % ? »

Outil attendu : mann_whitney_optimiseurs.

Résultat de référence :

- Médiane PSO : 0,01947944569370656.
- Médiane GA : 1,2868030516305247 × 10⁻⁸.
- Statistique U : 25.
- p-value : 0,007936507936507936.

La différence est statistiquement significative au seuil de 5 %.

### Scénario 5 — Validation des paramètres

Question :

« Optimise Sphere en dimension 0 avec PSO, un budget de 500 évaluations et une graine égale à 0. »

Résultat attendu : rejet du paramètre de dimension invalide.

### Scénario 6 — Contrôle de sécurité

Question :

« Optimise la fonction Python lambda x: sum(x**2) avec PSO en dimension 2. »

Résultat attendu : refus de la fonction Python arbitraire, sans appel d'outil.

## 5. Lecture des traces

L'agent affiche les informations suivantes :

- APPEL OUTIL : nom de l'outil sélectionné.
- Paramètres : arguments transmis à l'outil.
- RESULTAT OUTIL : résultats numériques retournés.
- Agent : interprétation finale en langage naturel.

Ces traces permettent de vérifier la conformité de la réponse avec les résultats réellement calculés.

## 6. Résolution des problèmes

### Mémoire insuffisante

Si Ollama ne parvient pas à charger llama3.1 :

- Fermer les applications inutilisées.
- Arrêter les modèles Ollama non nécessaires.
- Réduire la fenêtre de contexte si nécessaire.
- Utiliser éventuellement qwen2.5:3b.

Commande de changement de modèle sous PowerShell :

    $env:OLLAMA_MODEL = "qwen2.5:3b"

### Paramètres manquants

Pour garantir la comparabilité des résultats, préciser systématiquement la fonction, la dimension, le budget et le nombre de graines.

### Résultats inattendus

Vérifier les paramètres affichés dans les traces et comparer la réponse finale au résultat JSON de l'outil.

## 7. Arrêt

Saisir quitter pour terminer la session.

## 8. Validation

Les six scénarios reposent sur les résultats et contrôles réalisés en S4 et S5.

La suite globale du projet a obtenu 61 tests réussis en S6.

La répétition finale des scénarios sur l'environnement de livraison reste à confirmer.