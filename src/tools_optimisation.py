"""tools_optimisation.py - Outils LangChain du projet 5 (Membre C).

Regles (guide) : les outils recoivent des NOMS de fonctions, jamais du code ;
budget, dimension et nombre de graines sont plafonnes ; sortie en JSON simple
(dict avec float/int/str/list, pas de types NumPy).
Format de sortie documente dans docs/format_json_outils.md.
"""
from typing import Any, Dict
from scipy.stats import mannwhitneyu

import numpy as np
from langchain_core.tools import tool

from agent_tp_sma import (FONCTIONS_CONTINUES, DEFAULT_BOUNDS, ALGOS_CONTINUS,
                          generer_instance_tsp, algo_genetique_tsp)

MAX_BUDGET = 20000
MAX_GRAINES = 30
MAX_DIM = 50
MAX_VILLES = 100


def _plafonner(dim: int, budget: int, nb_graines: int = 1):
    return min(dim, MAX_DIM), min(budget, MAX_BUDGET), min(nb_graines, MAX_GRAINES)


def _lancer(algo: str, fonction: str, dim: int, budget: int, seed: int) -> float:
    """Wrapper vers les fonctions de B : algo(f, dim, bornes, budget, seed)
    renvoie (solution, meilleur_fitness, historique) ; on garde le fitness."""
    f = FONCTIONS_CONTINUES[fonction]
    bornes = DEFAULT_BOUNDS[fonction]
    _, meilleur, _ = ALGOS_CONTINUS[algo](f, dim, bornes, budget, seed)
    return float(meilleur)


@tool
def optimiser(algo: str, fonction: str, dim: int, budget: int, seed: int) -> Dict[str, Any]:
    """Lance UN algorithme d'optimisation (PSO, ACO, CLONALG ou GA) sur une fonction
    test (sphere, rastrigin ou rosenbrock) avec un budget d'evaluations fixe.
    Retourne la meilleure valeur trouvee."""
    algo = algo.upper()
    fonction = fonction.lower()
    if algo not in ALGOS_CONTINUS:
        return {"erreur": f"algo inconnu, choisir parmi {list(ALGOS_CONTINUS)}"}
    if fonction not in FONCTIONS_CONTINUES:
        return {"erreur": f"fonction inconnue, choisir parmi {list(FONCTIONS_CONTINUES)}"}
    dim, budget, _ = _plafonner(dim, budget)
    return {"algo": algo, "fonction": fonction, "dim": dim, "budget": budget,
            "seed": int(seed), "meilleure_valeur": _lancer(algo, fonction, dim, budget, seed)}


@tool
def comparer_optimiseurs(fonction: str, dim: int, budget: int, nb_graines: int) -> Dict[str, Any]:
    """Compare tous les algorithmes continus (PSO, ACO, CLONALG, GA) sur une fonction
    test (sphere, rastrigin ou rosenbrock) avec le meme budget et plusieurs graines.
    Retourne moyenne, mediane, pire cas et ecart-type par algorithme."""
    fonction = fonction.lower()
    if fonction not in FONCTIONS_CONTINUES:
        return {"erreur": f"fonction inconnue, choisir parmi {list(FONCTIONS_CONTINUES)}"}
    dim, budget, nb_graines = _plafonner(dim, budget, nb_graines)
    resultats = {}
    for algo in ALGOS_CONTINUS:
        s = np.array([_lancer(algo, fonction, dim, budget, g) for g in range(nb_graines)])
        resultats[algo] = {"moyenne": float(s.mean()), "mediane": float(np.median(s)),
                           "pire": float(s.max()), "ecart_type": float(s.std())}
    return {"fonction": fonction, "dim": dim, "budget": budget,
            "nb_graines": nb_graines, "resultats": resultats}


@tool
def optimiser_tsp(nb_villes: int, budget: int, seed: int) -> Dict[str, Any]:
    """Resout un TSP aleatoire de nb_villes villes avec l'algorithme genetique
    (croisement OX, mutation par echange). Retourne la longueur du tour et le tour."""
    nb_villes, budget = min(nb_villes, MAX_VILLES), min(budget, MAX_BUDGET)
    _, D = generer_instance_tsp(nb_villes, seed)
    tour, longueur, _ = algo_genetique_tsp(D, budget, seed)
    return {"nb_villes": nb_villes, "budget": budget, "seed": int(seed),
            "longueur": float(longueur), "tour": [int(v) for v in tour]}

@tool
def mann_whitney_optimiseurs(
    fonction: str,
    dim: int,
    budget: int,
    nb_graines: int,
    algo_a: str,
    algo_b: str
) -> Dict[str, Any]:
    """Compare deux algorithmes avec le test statistique
    de Mann-Whitney sur une fonction test et plusieurs graines.
    Retourne les medianes, la p-value et la significativite."""

    fonction = fonction.lower()
    algo_a = algo_a.upper()
    algo_b = algo_b.upper()

    if fonction not in FONCTIONS_CONTINUES:
        return {"erreur": "Fonction inconnue"}

    if algo_a not in ALGOS_CONTINUS or algo_b not in ALGOS_CONTINUS:
        return {"erreur": "Algorithme inconnu"}

    if dim <= 0 or budget <= 0 or nb_graines <= 0:
        return {"erreur": "Les parametres doivent etre positifs"}

    dim, budget, nb_graines = _plafonner(
        dim, budget, nb_graines
    )

    a = [
        _lancer(algo_a, fonction, dim, budget, g)
        for g in range(nb_graines)
    ]

    b = [
        _lancer(algo_b, fonction, dim, budget, g)
        for g in range(nb_graines)
    ]

    p = float(
        mannwhitneyu(a, b, alternative="two-sided").pvalue
    )

    return {
        "algo_a": algo_a,
        "algo_b": algo_b,
        "mediane_a": float(np.median(a)),
        "mediane_b": float(np.median(b)),
        "p_value": p,
        "significatif": p < 0.05
    }