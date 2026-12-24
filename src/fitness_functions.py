"""
fitness_functions.py - Adaptateur de compatibilité vers `optim_core.py`.
Projet 5 : Optimisation multi-agents (PSO, ACO, CLONALG, GA)
Rôle : Membre B (Quant / Python)

Conserve l'interface historique en anglais (`BOUNDS`, `FUNCTIONS`,
`generate_tsp_instance`, `tsp_fitness`, `nearest_neighbor_tsp`) tout en
déléguant l'implémentation unique à `optim_core.py`.
"""

from typing import Any, List, Tuple
import numpy as np

try:
    from .optim_core import (
        DEFAULT_BOUNDS as BOUNDS,
        FONCTIONS_CONTINUES as FUNCTIONS,
        OPTIMA,
        generer_instance_tsp as _generer_instance_tsp,
        longueur_tour as _longueur_tour,
        plus_proche_voisin as _plus_proche_voisin,
        rastrigin,
        rosenbrock,
        sphere,
    )
except ImportError:
    from optim_core import (
        DEFAULT_BOUNDS as BOUNDS,
        FONCTIONS_CONTINUES as FUNCTIONS,
        OPTIMA,
        generer_instance_tsp as _generer_instance_tsp,
        longueur_tour as _longueur_tour,
        plus_proche_voisin as _plus_proche_voisin,
        rastrigin,
        rosenbrock,
        sphere,
    )


def generate_tsp_instance(
    n_cities: int = 20,
    seed: int = 42,
    box_size: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Délègue la génération d'instance TSP à `optim_core.generer_instance_tsp`."""
    return _generer_instance_tsp(n_villes=n_cities, seed=seed, boite=box_size)


def tsp_fitness(tour: Any, dist_matrix: np.ndarray) -> float:
    """Délègue l'évaluation de tour TSP à `optim_core.longueur_tour`."""
    return _longueur_tour(tour=tour, D=dist_matrix)


def nearest_neighbor_tsp(dist_matrix: np.ndarray, start_city: int = 0) -> Tuple[List[int], float]:
    """Délègue l'heuristique gloutonne à `optim_core.plus_proche_voisin`."""
    return _plus_proche_voisin(D=dist_matrix, depart=start_city)


__all__ = [
    "sphere",
    "rastrigin",
    "rosenbrock",
    "BOUNDS",
    "OPTIMA",
    "FUNCTIONS",
    "generate_tsp_instance",
    "tsp_fitness",
    "nearest_neighbor_tsp",
]
