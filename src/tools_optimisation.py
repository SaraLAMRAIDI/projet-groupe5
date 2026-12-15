"""tools_optimisation.py - Outils LangChain du projet 5 (Membre C).

Regles (guide) : les outils recoivent des NOMS de fonctions, jamais du code ;
budget, dimension et nombre de graines sont plafonnes ; sortie en JSON simple
(dict avec float/int/str/list, pas de types NumPy).
Format de sortie documente dans docs/format_json_outils.md.
"""
from typing import Any, Dict

import numpy as np
from langchain_core.tools import tool

from agent_tp_sma import (
    FONCTIONS_CONTINUES,
    DEFAULT_BOUNDS,
    ALGOS_CONTINUS,
    ALGOS_TSP,
    calculer_mann_whitney,
    executer_tsp,
    executer_comparaison_tsp,
)

MAX_BUDGET = 20000
MAX_GRAINES = 30
MAX_DIM = 50
MAX_VILLES = 100

def _valider_continu(
    fonction: str,
    dim: int,
    budget: int,
    nb_graines: int = 1
):
    """Valide les parametres des outils continus."""

    if fonction not in FONCTIONS_CONTINUES:
        return "Fonction inconnue"

    if dim <= 0:
        return "La dimension doit etre positive"

    if budget <= 0:
        return "Le budget doit etre positif"

    if nb_graines <= 0:
        return "Le nombre de graines doit etre positif"

    if fonction == "rosenbrock" and dim < 2:
        return "Rosenbrock exige une dimension >= 2"

    return None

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
def optimiser(
    algo: str,
    fonction: str,
    dim: int,
    budget: int,
    seed: int
) -> Dict[str, Any]:
    """Optimise une fonction sphere, rastrigin ou rosenbrock
    avec PSO, ACO, CLONALG ou GA et un budget fixe."""

    algo = algo.strip().upper()
    fonction = fonction.strip().lower()

    if algo not in ALGOS_CONTINUS:
        return {
            "erreur": f"Algorithme inconnu : {algo}"
        }

    erreur = _valider_continu(fonction, dim, budget)

    if erreur:
        return {"erreur": erreur}

    if seed < 0:
        return {"erreur": "La graine doit etre positive ou nulle"}

    dim, budget, _ = _plafonner(dim, budget)

    try:
        meilleur = _lancer(
            algo, fonction, dim, budget, seed
        )

        return {
            "algo": algo,
            "fonction": fonction,
            "dim": dim,
            "budget": budget,
            "seed": int(seed),
            "meilleure_valeur": float(meilleur)
        }

    except ValueError as e:
        return {"erreur": str(e)}




@tool
def comparer_optimiseurs(
    fonction: str,
    dim: int,
    budget: int,
    nb_graines: int
) -> Dict[str, Any]:
    """Compare PSO, ACO, CLONALG et GA sur une fonction
    avec le meme budget et les memes graines.
    Retourne moyenne, mediane, pire et ecart-type."""

    fonction = fonction.strip().lower()

    erreur = _valider_continu(
        fonction, dim, budget, nb_graines
    )

    if erreur:
        return {"erreur": erreur}

    dim, budget, nb_graines = _plafonner(
        dim, budget, nb_graines
    )

    resultats = {}

    try:
        for algo in ALGOS_CONTINUS:

            valeurs = np.array([
                _lancer(
                    algo, fonction, dim, budget, g
                )
                for g in range(nb_graines)
            ])

            resultats[algo] = {
                "moyenne": float(valeurs.mean()),
                "mediane": float(np.median(valeurs)),
                "pire": float(valeurs.max()),
                "ecart_type": float(valeurs.std())
            }

        return {
            "fonction": fonction,
            "dim": dim,
            "budget": budget,
            "nb_graines": nb_graines,
            "resultats": resultats
        }

    except ValueError as e:
        return {"erreur": str(e)}




@tool
def optimiser_tsp(
    nb_villes: int,
    budget: int,
    seed: int = 42,
    algo: str = "GA_TSP",
    comparer: bool = False,
    nb_graines: int = 10
) -> Dict[str, Any]:
    """Resout un probleme TSP avec GA_TSP ou ACO_TSP.

    Si comparer=True, compare GA_TSP et ACO_TSP
    sur plusieurs graines et sur une instance fixe,
    avec le plus proche voisin comme reference.

    Args:
        nb_villes: Nombre de villes.
        budget: Budget d'evaluations par execution.
        seed: Graine aleatoire ou graine de l'instance.
        algo: GA_TSP ou ACO_TSP.
        comparer: Active la comparaison des solveurs.
        nb_graines: Nombre de graines pour la comparaison.
    """

    if nb_villes <= 1:
        return {"erreur": "Il faut au moins deux villes"}

    if budget <= 0:
        return {"erreur": "Le budget doit etre positif"}

    if seed < 0:
        return {
            "erreur": "La graine doit etre positive ou nulle"
        }

    if nb_graines <= 0:
        return {
            "erreur": "Le nombre de graines doit etre positif"
        }

    nb_villes = min(nb_villes, MAX_VILLES)
    budget = min(budget, MAX_BUDGET)
    nb_graines = min(nb_graines, MAX_GRAINES)

    algo = algo.strip().upper()

    # Accepter aussi les noms courts.
    if algo == "GA":
        algo = "GA_TSP"

    if algo == "ACO":
        algo = "ACO_TSP"

    try:
        if comparer:
            return executer_comparaison_tsp(
                nb_villes=nb_villes,
                budget=budget,
                nb_graines=nb_graines,
                seed_instance=seed
            )

        if algo not in ALGOS_TSP:
            return {
                "erreur": f"Algorithme TSP inconnu : {algo}"
            }

        return executer_tsp(
            nb_villes=nb_villes,
            budget=budget,
            seed=seed,
            algo=algo
        )

    except ValueError as e:
        return {"erreur": str(e)}


@tool
def mann_whitney_optimiseurs(
    fonction: str,
    dim: int,
    budget: int,
    nb_graines: int,
    algo_a: str,
    algo_b: str
) -> Dict[str, Any]:
    """Compare deux algorithmes avec le test bilatéral
    de Mann-Whitney et retourne les medianes,
    la statistique U, la p-value et la significativite."""

    fonction = fonction.strip().lower()
    algo_a = algo_a.strip().upper()
    algo_b = algo_b.strip().upper()

    erreur = _valider_continu(
        fonction, dim, budget, nb_graines
    )

    if erreur:
        return {"erreur": erreur}

    if algo_a not in ALGOS_CONTINUS:
        return {"erreur": "Premier algorithme inconnu"}

    if algo_b not in ALGOS_CONTINUS:
        return {"erreur": "Deuxieme algorithme inconnu"}

    dim, budget, nb_graines = _plafonner(
        dim, budget, nb_graines
    )

    try:
        a = [
            _lancer(algo_a, fonction, dim, budget, g)
            for g in range(nb_graines)
        ]

        b = [
            _lancer(algo_b, fonction, dim, budget, g)
            for g in range(nb_graines)
        ]

        statistiques = calculer_mann_whitney(a, b)

        return {
            "algo_a": algo_a,
            "algo_b": algo_b,
            **statistiques
        }

    except ValueError as e:
        return {"erreur": str(e)}
