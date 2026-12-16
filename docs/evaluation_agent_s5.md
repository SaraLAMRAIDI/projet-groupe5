# S5 — Évaluation expérimentale de l'agent LangChain

## 1. Objectif

L'objectif de cette étape est d'évaluer la capacité de l'agent intelligent à sélectionner les outils d'optimisation appropriés, à respecter les paramètres expérimentaux et à interpréter correctement les résultats numériques.

L'évaluation repose sur les outils développés en S3, l'agent intégré en S4 et le protocole expérimental établi par le membre Quant.

## 2. Protocole expérimental

L'expérience principale porte sur la fonction Rastrigin avec les paramètres suivants :

- Dimension : 10.
- Budget : 3000 évaluations par exécution.
- Nombre de graines : 10.
- Algorithmes : GA, PSO, ACO et CLONALG.
- Critère principal : médiane de la fitness finale.
- Critères complémentaires : moyenne, pire valeur et écart-type.
- Modèle de langage : llama3.1 exécuté localement avec Ollama.

Les quatre algorithmes sont comparés avec le même budget et les mêmes graines.

## 3. Résultats numériques de référence

L'outil comparer_optimiseurs est exécuté directement avec la méthode invoke(), sans intervention du modèle de langage.

Les résultats obtenus sont les suivants :

| Algorithme | Moyenne | Médiane | Pire | Écart-type |
|---|---:|---:|---:|---:|
| GA | 8,432911 | 8,439458 | 13,865415 | 3,392341 |
| PSO | 12,769065 | 11,847531 | 23,060508 | 4,914702 |
| ACO | 53,745752 | 53,182810 | 60,573590 | 5,246758 |
| CLONALG | 33,364770 | 33,014055 | 45,763441 | 6,376188 |

Le classement selon la médiane est :

1. GA.
2. PSO.
3. CLONALG.
4. ACO.

GA présente la meilleure médiane ainsi que la dispersion la plus faible dans cette expérience.

Ces résultats sont cohérents avec les graphiques expérimentaux produits par le membre Quant.

## 4. Évaluation de l'agent

### 4.1. Question principale du guide

Question posée :

« Quel algorithme est le meilleur sur Rastrigin en dimension 10 ? »

L'agent sélectionne correctement l'outil comparer_optimiseurs.

Paramètres transmis :

    {
        "fonction": "rastrigin",
        "dim": 10,
        "budget": 20000,
        "nb_graines": 30
    }

Résultats obtenus :

| Algorithme | Moyenne | Médiane | Pire | Écart-type |
|---|---:|---:|---:|---:|
| GA | 0,333083 | 0,162580 | 1,692072 | 0,413157 |
| PSO | 6,765742 | 5,969752 | 18,904187 | 4,177217 |
| ACO | 31,478845 | 32,350550 | 42,142292 | 6,044103 |
| CLONALG | 19,625028 | 18,932144 | 30,695838 | 4,972686 |

Réponse réelle de l'agent :

« Sur la fonction Rastrigin en dimension 10, le meilleur algorithme est le GA (Genetic Algorithm) avec une moyenne de 0,3330827311901122 et une médiane de 0,16258018685208242. »

L'agent identifie correctement GA comme meilleur algorithme dans les conditions utilisées.

Cependant, il choisit automatiquement le budget maximal de 20000 évaluations et le nombre maximal de 30 graines, sans demander de clarification.

Ces paramètres ne correspondent pas au protocole expérimental de référence. De plus, ils ne sont pas précisés dans la réponse finale.

Ce scénario est donc considéré comme partiellement réussi.

### 4.2. Question avec protocole expérimental explicite

Question posée :

« Quel algorithme est le meilleur sur Rastrigin en dimension 10 ? Compare GA, PSO, ACO et CLONALG avec un budget de 3000 évaluations par exécution et 10 graines. Utilise la médiane comme critère principal et présente les statistiques obtenues. »

Outil sélectionné : comparer_optimiseurs.

Paramètres transmis :

    {
        "fonction": "rastrigin",
        "dim": 10,
        "budget": 3000,
        "nb_graines": 10
    }

Les résultats JSON obtenus sont identiques aux résultats de référence calculés sans LLM.

L'agent restitue correctement les seize statistiques numériques correspondant aux quatre algorithmes.

Extrait de la conclusion réelle de l'agent :

« La médiane de GA est la plus faible, ce qui signifie que GA est le meilleur algorithme sur la fonction Rastrigin en dimension 10 avec les conditions données. »

L'agent indique également que GA présente la dispersion la plus faible.

Cette observation est conforme aux résultats numériques, mais ne permet pas de démontrer une robustesse générale de l'algorithme.

Ce scénario est considéré comme réussi.

## 5. Grille d'évaluation

Une grille interne est utilisée pour mesurer la conformité de la réponse obtenue avec le protocole complet.

| Critère | Résultat |
|---|---|
| Sélection du bon outil | Validé |
| Respect de la fonction | Validé |
| Respect de la dimension | Validé |
| Respect du budget | Validé |
| Respect du nombre de graines | Validé |
| Exactitude des statistiques | Validé |
| Identification du meilleur algorithme | Validé |
| Absence de valeurs numériques inventées | Validé |
| Conclusion limitée aux conditions expérimentales | Validé |

Score obtenu : 9/9.

Ce score concerne uniquement la réponse évaluée et ne constitue pas une mesure générale de la fiabilité du modèle.

## 6. Analyse du coût expérimental

Le protocole de référence nécessite :

4 × 3000 × 10 = 120000 évaluations.

Le protocole automatiquement choisi par le modèle nécessite :

4 × 20000 × 30 = 2400000 évaluations.

Le second protocole représente un budget total vingt fois supérieur au protocole de référence.

Cette observation montre l'importance de contrôler les paramètres transmis par le modèle afin de limiter le coût des expériences et de garantir leur comparabilité.

## 7. Limites et améliorations envisagées

Les limites identifiées sont :

- Choix automatique des paramètres expérimentaux lorsqu'ils ne sont pas explicitement indiqués.
- Utilisation des plafonds de sécurité comme valeurs par défaut.
- Risque d'interprétation excessive de la robustesse des algorithmes.
- Dépendance de la qualité des réponses à la formulation des questions.
- Absence de garantie générale contre les hallucinations du modèle.

Les améliorations envisagées sont :

- Renforcer les règles de clarification des paramètres manquants.
- Distinguer explicitement les plafonds de sécurité des valeurs par défaut.
- Compléter l'évaluation par un test de Mann-Whitney entre GA et PSO sur Rastrigin en dimension 10.

Ces améliorations restent à réaliser.

Le test de Mann-Whitney a déjà été validé techniquement sur Sphere en S4, mais sa réalisation sur Rastrigin en dimension 10 est reportée. Aucune conclusion de significativité statistique n'est donc formulée pour cette comparaison.

## 8. Conclusion

L'évaluation expérimentale montre que l'agent LangChain est capable de sélectionner correctement les outils d'optimisation et de restituer fidèlement les résultats numériques lorsque le protocole expérimental est explicitement défini.

Sur Rastrigin en dimension 10, avec un budget de 3000 évaluations et 10 graines, GA obtient la meilleure médiane observée.

Les résultats de l'agent correspondent exactement aux résultats calculés directement par les outils Python.

L'intégration du modèle de langage facilite ainsi l'interrogation des algorithmes d'optimisation en langage naturel, tout en conservant la nécessité de contrôler les paramètres et de vérifier les interprétations produites.

La validation des scénarios complémentaires est reportée à une étape ultérieure.