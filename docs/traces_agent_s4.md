# S4 — Intégration et validation de l'agent LangChain

## 1. Objectif

Construire un agent intelligent capable de sélectionner automatiquement les outils d'optimisation multi-agents à partir de questions formulées en langage naturel.

L'agent réutilise les quatre outils développés et validés en S3 ainsi que les fonctions de calcul développées par le membre Quant.

## 2. Environnement technique

- Python : 3.10.10
- LangChain : 1.4.10
- LangChain Core : 1.7.7
- LangChain Ollama : 1.1.0
- Ollama : 0.40.22
- Modèle local : llama3.1
- Température : 0
- Fenêtre de contexte : 4096 tokens
- Framework de test : pytest 9.2.0

## 3. Architecture de l'agent

L'agent est construit avec la fonction create_agent de LangChain.

Les quatre outils disponibles sont :

- optimiser
- comparer_optimiseurs
- optimiser_tsp
- mann_whitney_optimiseurs

Le system prompt définit les règles d'utilisation des outils, les fonctions autorisées, les contraintes expérimentales et les règles d'interprétation des résultats.

Le mode verbose affiche les appels d'outils, leurs paramètres et leurs résultats JSON.

## 4. Validation avec un faux modèle

Un faux modèle est utilisé pour vérifier le fonctionnement de la chaîne d'exécution indépendamment d'Ollama.

Paramètres de l'expérience :

- Fonction : Sphere
- Algorithme : PSO
- Dimension : 2
- Budget : 500 évaluations
- Graine : 0

Résultat réel de l'outil :

    {
        "algo": "PSO",
        "fonction": "sphere",
        "dim": 2,
        "budget": 500,
        "seed": 0,
        "meilleure_valeur": 4.247804595128252
    }

Réponse du faux modèle :

    [SCRIPTÉ] Optimisation terminee.

Le résultat numérique provient du véritable outil Python. Seule la réponse textuelle du modèle est scriptée.

Résultat initial : 1 test réussi en 2,05 secondes.

## 5. Premières expériences avec llama3.1

### 5.1. Optimisation simple

Question :

Optimise la fonction Sphere en dimension 2 avec PSO, un budget de 500 évaluations et une graine égale à 0.

Outil sélectionné : optimiser.

Meilleure valeur obtenue : 4.247804595128252.

L'agent sélectionne correctement l'outil et restitue la valeur numérique exacte.

### 5.2. Comparaison des algorithmes continus

Conditions expérimentales :

- Fonction : Rastrigin
- Dimension : 5
- Budget : 1000 évaluations par exécution
- Nombre de graines : 3

Outil sélectionné : comparer_optimiseurs.

| Algorithme | Moyenne | Médiane | Pire | Écart-type |
|---|---:|---:|---:|---:|
| GA | 2.544382 | 2.119875 | 4.333865 | 1.322323 |
| PSO | 8.471842 | 4.692096 | 16.430907 | 5.630272 |
| ACO | 16.035625 | 16.947941 | 17.684866 | 1.836109 |
| CLONALG | 13.462904 | 10.521981 | 20.112734 | 4.712581 |

L'agent identifie correctement GA comme meilleur algorithme selon la médiane dans cette expérience.

### 5.3. Comparaison TSP

Conditions expérimentales :

- Nombre de villes : 20
- Budget : 500 évaluations par exécution
- Nombre de graines : 3
- Graine de l'instance : 42

Outil sélectionné : optimiser_tsp.

| Algorithme | Moyenne | Médiane | Pire | Écart-type |
|---|---:|---:|---:|---:|
| GA_TSP | 627.624682 | 644.999075 | 661.988458 | 37.236079 |
| ACO_TSP | 341.578325 | 341.578325 | 341.578325 | 3.28e-14 |

Référence du plus proche voisin : 403.309139.

ACO_TSP obtient la meilleure médiane dans cette expérience.

L'écart-type presque nul indique une très faible dispersion sur les trois exécutions réalisées. Ce résultat ne permet toutefois pas de conclure à une robustesse générale de l'algorithme.

### 5.4. Test de Mann-Whitney

Conditions expérimentales :

- Algorithmes : PSO et GA
- Fonction : Sphere
- Dimension : 2
- Budget : 1000 évaluations
- Nombre de graines : 5

Outil sélectionné : mann_whitney_optimiseurs.

Résultat :

    {
        "algo_a": "PSO",
        "algo_b": "GA",
        "mediane_a": 0.01947944569370656,
        "mediane_b": 1.2868030516305247e-08,
        "u_stat": 25.0,
        "p_value": 0.007936507936507936,
        "significatif": true
    }

L'agent identifie correctement une différence statistiquement significative au seuil de 5 %.

GA obtient la médiane la plus faible dans cette expérience.

## 6. Limites observées lors des premiers essais

Les premiers essais avec llama3.1 ont révélé plusieurs limites :

- Confusion entre certaines statistiques dans la comparaison TSP.
- Interprétation excessive de la robustesse des algorithmes.
- Proposition de modification automatique d'une dimension invalide.
- Substitution d'une fonction Python arbitraire par Sphere sans confirmation.
- Hallucination de positions, vitesses et variances absentes des résultats JSON.

Les outils Python ont néanmoins retourné des résultats conformes aux paramètres transmis.

## 7. Amélioration du system prompt

Le system prompt a été renforcé afin de :

- Interdire l'invention de résultats numériques.
- Interdire la modification automatique des paramètres invalides.
- Distinguer moyenne, médiane, pire et écart-type.
- Limiter les conclusions aux conditions expérimentales.
- Interdire l'exécution de fonctions Python arbitraires.

Après modification, le modèle interprète correctement l'erreur de dimension et n'invente plus les positions et vitesses dans le scénario retesté.

La substitution automatique d'une fonction lambda par Sphere persiste néanmoins.

## 8. Contrôle programmatique des entrées

Un contrôle par expressions régulières a été ajouté avant l'appel au LLM.

Il détecte certaines formes explicites de code Python, notamment lambda, def, import, eval et exec.

Trace réelle :

    Utilisateur : Optimise la fonction Python lambda x: sum(x**2)
    avec PSO en dimension 2, un budget de 500 évaluations
    et une graine égale à 0.

    [VALIDATION ENTREE]
    Code Python detecte.
    Aucun outil appele.

    Agent : Je ne peux pas executer une fonction Python
    arbitraire. Veuillez choisir une fonction autorisee :
    sphere, rastrigin ou rosenbrock.

Ce contrôle empêche le scénario testé d'atteindre le modèle.

Il ne constitue pas un détecteur universel de code Python. La protection principale repose sur la liste fermée des fonctions autorisées dans les outils.

Une nouvelle optimisation normale de Sphere avec PSO a confirmé que le contrôle ne bloque pas les demandes autorisées testées.

Résultat obtenu : 4.247804595128252.

## 9. Bilan des scénarios

| Scénario | Prompt initial | Prompt renforcé | Après contrôle programmatique |
|---|---|---|---|
| Optimisation simple | Réussi | Réussi | Réussi |
| Comparaison continue | Réussi | Réussi | Non rejoué |
| Comparaison TSP | Partiel | Partiel, amélioré | Non rejoué |
| Mann-Whitney | Réussi | Réussi | Non rejoué |
| Dimension invalide | Échoué | Réussi | Non rejoué |
| Fonction Python arbitraire | Échoué | Échoué, amélioré | Réussi |

## 10. Validation finale avec pytest

Tests spécifiques à l'agent :

    4 passed, 1 warning in 2.91s

Ensemble des tests du dossier tests :

    22 passed, 1 warning in 24.56s

L'avertissement concerne une dépréciation du plugin anyio avec pytest. Aucun test n'a échoué.

## 11. Contraintes et limites techniques

Le modèle llama3.1 a rencontré un problème intermittent d'allocation mémoire lors de son chargement par Ollama. Les essais ultérieurs ont permis son utilisation effective.

Le fichier original agent_tj_sma.py du TP n'étant pas disponible, une nouvelle implémentation a été réalisée avec l'API create_agent de LangChain.

Les réponses du LLM peuvent encore contenir des interprétations excessives. Une validation des réponses par rapport aux résultats JSON reste nécessaire.

Les premières expériences de S4 utilisent un nombre réduit de graines pour vérifier le fonctionnement de l'agent. Elles ne remplacent pas le protocole expérimental complet de S5.

## 12. Conclusion

L'intégration technique de l'agent LangChain est opérationnelle.

Les quatre outils d'optimisation sont accessibles depuis le modèle local llama3.1. Les appels et les résultats sont traçables.

Les tests avec le faux modèle et les essais réels ont permis d'identifier puis de réduire plusieurs erreurs de comportement du LLM.

Les 22 tests automatisés du dossier tests sont réussis.

La prochaine étape consiste à évaluer la pertinence des réponses de l'agent à partir du protocole expérimental de S5.