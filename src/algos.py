"""
algos.py - Métaheuristiques d'optimisation multi-agents (PSO, ACO, CLONALG, Génétique).
Projet 5 : Optimisation multi-agents (SMA)
Rôle : Membre B (Quant / Python)
Semaines 2-6 : Implémentation, comparateur, helpers outils et finalisation

Tous les algorithmes continus partagent l'interface commune :
    def algo(f, dim, bornes, budget, seed=42, **kwargs) -> (meilleure_sol, meilleur_fitness, historique)
"""

from typing import Callable, Tuple, List, Dict, Any, Optional, Iterable, Union, Sequence
import numpy as np
import pandas as pd

try:
    from .optim_core import (
        CompteurEvaluations,
        BudgetDepasseException,
        longueur_tour,
        generer_instance_tsp,
        plus_proche_voisin,
        valider_parametres_continus,
        valider_matrice_distances,
        FONCTIONS_CONTINUES,
        DEFAULT_BOUNDS,
    )
except ImportError:
    from optim_core import (
        CompteurEvaluations,
        BudgetDepasseException,
        longueur_tour,
        generer_instance_tsp,
        plus_proche_voisin,
        valider_parametres_continus,
        valider_matrice_distances,
        FONCTIONS_CONTINUES,
        DEFAULT_BOUNDS,
    )


# =============================================================================
# 1. Utilitaires Internes & Algorithme Génétique Continu
# =============================================================================

def _selection_tournoi(
    pop: Union[np.ndarray, Sequence[np.ndarray]],
    fitness: np.ndarray,
    tournament_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sélectionne un individu par tournoi sans remise de taille `tournament_size`."""
    candidats = rng.choice(len(pop), size=tournament_size, replace=False)
    meilleur_idx = int(candidats[int(np.argmin(fitness[candidats]))])
    return pop[meilleur_idx].copy()


def algo_genetique(
    f: Callable[[np.ndarray], float],
    dim: int,
    bornes: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    pc: float = 0.8,
    pm: float = 0.1,
    n_elite: int = 1,
    tournament_size: int = 3,
    **kwargs: Any
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Algorithme Génétique pour optimisation continue dans un hypercube [lower, upper]^dim.
    
    Opérateurs :
        - Sélection par tournoi (taille k=tournament_size).
        - Croisement arithmétique / BLX-alpha (probabilité pc).
        - Mutation gaussienne proportionnelle à l'amplitude des bornes (probabilité pm par gène).
        - Élitisme strict conservant les n_elite meilleures solutions.
        - Arrêt exact au budget d'évaluations via CompteurEvaluations.
        
    Paramètres :
        f : Fonction objectif à minimiser f(x) -> float.
        dim : Dimension du problème.
        bornes : Tuple (min, max) définissant l'espace de recherche.
        budget : Nombre maximal d'évaluations de f.
        seed : Graine pseudo-aléatoire pour la reproductibilité.
        pop_size : Taille de la population (défaut 50).
        pc : Probabilité de croisement (défaut 0.8).
        pm : Probabilité de mutation par variable (défaut 0.1).
        n_elite : Nombre d'élites conservés sans modification (défaut 1).
        tournament_size : Taille du tournoi de sélection (défaut 3).
        
    Retourne :
        (meilleure_solution, meilleur_fitness, historique_par_eval)
    """
    dim, bornes, budget = valider_parametres_continus(dim, bornes, budget)
    pop_size = int(pop_size)
    if pop_size < 1:
        raise ValueError(f"pop_size doit être >= 1, reçu: {pop_size}")
    # Borne la taille du tournoi et de l'élitisme pour éviter un tirage sans remise impossible
    # lorsque l'appelant spécifie une petite population (ex. pop_size=2).
    t_size = max(1, min(int(tournament_size), pop_size))
    elite_count = max(0, min(int(n_elite), pop_size - 1))

    rng = np.random.default_rng(seed)
    compteur = CompteurEvaluations(f, budget)
    lower, upper = bornes
    sigma_mut = 0.1 * (upper - lower)

    # 1. Initialisation uniforme de la population
    pop = rng.uniform(lower, upper, size=(pop_size, dim))
    fitness = np.full(pop_size, np.inf)

    try:
        for i in range(pop_size):
            fitness[i] = compteur(pop[i])
    except BudgetDepasseException:
        return compteur.resultats()

    # 2. Boucle générationnelle avec arrêt exact au budget
    try:
        while not compteur.est_epuise():
            # Tri des élites actuels
            indices_tries = np.argsort(fitness)
            nouvelle_pop: List[np.ndarray] = [pop[idx].copy() for idx in indices_tries[:elite_count]]
            nouveaux_fits: List[float] = [fitness[idx] for idx in indices_tries[:elite_count]]

            # Reproduction
            while len(nouvelle_pop) < pop_size:
                p1 = _selection_tournoi(pop, fitness, t_size, rng)
                p2 = _selection_tournoi(pop, fitness, t_size, rng)

                # Croisement
                if rng.uniform(0.0, 1.0) < pc:
                    alpha = rng.uniform(-0.1, 1.1, size=dim)
                    c1 = alpha * p1 + (1.0 - alpha) * p2
                    c2 = alpha * p2 + (1.0 - alpha) * p1
                else:
                    c1 = p1.copy()
                    c2 = p2.copy()

                for enfant in (c1, c2):
                    if len(nouvelle_pop) >= pop_size:
                        break

                    # Mutation gaussienne
                    masque = rng.uniform(0.0, 1.0, size=dim) < pm
                    if np.any(masque):
                        enfant[masque] += rng.normal(0.0, sigma_mut, size=np.sum(masque))

                    # Projection dans les bornes
                    enfant = np.clip(enfant, lower, upper)

                    # Évaluation avec contrôle strict
                    fit_enfant = compteur(enfant)
                    nouvelle_pop.append(enfant)
                    nouveaux_fits.append(fit_enfant)

            pop = np.array(nouvelle_pop)
            fitness = np.array(nouveaux_fits)

    except BudgetDepasseException:
        pass

    return compteur.resultats()


# =============================================================================
# 2. Algorithme Génétique pour le TSP (Croisement OX)
# =============================================================================

def croisement_ox(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Croisement d'ordre (Order Crossover - OX) pour permutations.
    Préserve l'ordre relatif et garantit une permutation valide.
    """
    n = len(p1)
    pts = np.sort(rng.choice(n + 1, size=2, replace=False))
    c1, c2 = pts[0], pts[1]

    def ox_one_child(parent_a: np.ndarray, parent_b: np.ndarray) -> np.ndarray:
        child = np.full(n, -1, dtype=int)
        # Copie de la sous-séquence
        child[c1:c2] = parent_a[c1:c2]
        elements_presents = set(child[c1:c2])

        # Remplissage circulaire depuis c2 à partir de parent_b
        pos_b = [i % n for i in range(c2, c2 + n)]
        idx_fill = c2 % n

        for idx in pos_b:
            val = parent_b[idx]
            if val not in elements_presents:
                child[idx_fill] = val
                elements_presents.add(val)
                idx_fill = (idx_fill + 1) % n

        # Invariant : chaque ville présente exactement une fois
        assert len(set(child)) == n and len(child) == n, "Échec d'invariant de permutation OX"
        return child

    return ox_one_child(p1, p2), ox_one_child(p2, p1)


def algo_genetique_tsp(
    D: np.ndarray,
    budget: int,
    seed: int = 42,
    pop_size: int = 40,
    pc: float = 0.8,
    pm: float = 0.2,
    n_elite: int = 1,
    tournament_size: int = 3,
    **kwargs: Any
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Algorithme Génétique appliqué au problème du voyageur de commerce (TSP).
    
    Opérateurs :
        - Représentation : permutations de {0, ..., n_villes-1}.
        - Sélection par tournoi (k=tournament_size).
        - Croisement d'ordre (OX).
        - Mutation par échange (swap de deux villes avec probabilité pm).
        - Élitisme strict.
        - Invariant : chaque solution générée est une permutation strictement valide.
        
    Paramètres :
        D : Matrice carrée (n_villes, n_villes) des distances.
        budget : Nombre maximal d'évaluations de la longueur du tour.
        seed : Graine pseudo-aléatoire.
        pop_size : Taille de la population.
        pc : Probabilité de croisement OX.
        pm : Probabilité de mutation par permutation.
        n_elite : Nombre de meilleurs tours préservés.
        tournament_size : Taille du tournoi.
        
    Retourne :
        (meilleur_tour, meilleure_longueur, historique_par_eval)
    """
    D = valider_matrice_distances(D)
    budget = int(budget)
    pop_size = int(pop_size)
    if pop_size < 1:
        raise ValueError(f"pop_size doit être >= 1, reçu: {pop_size}")
    t_size = max(1, min(int(tournament_size), pop_size))
    elite_count = max(0, min(int(n_elite), pop_size - 1))

    rng = np.random.default_rng(seed)
    n_villes = len(D)

    def eval_tour(tour: np.ndarray) -> float:
        return longueur_tour(tour, D)

    compteur = CompteurEvaluations(eval_tour, budget)

    # 1. Initialisation par permutations aléatoires
    pop = [rng.permutation(n_villes) for _ in range(pop_size)]
    fitness = np.full(pop_size, np.inf)

    try:
        for i in range(pop_size):
            # Vérification invariant
            assert len(set(pop[i])) == n_villes, "Permutation initiale invalide."
            fitness[i] = compteur(pop[i])
    except BudgetDepasseException:
        return compteur.resultats()

    # 2. Reproduction
    try:
        while not compteur.est_epuise():
            indices_tries = np.argsort(fitness)
            nouvelle_pop = [pop[idx].copy() for idx in indices_tries[:elite_count]]
            nouveaux_fits = [fitness[idx] for idx in indices_tries[:elite_count]]

            while len(nouvelle_pop) < pop_size:
                p1 = _selection_tournoi(pop, fitness, t_size, rng)
                p2 = _selection_tournoi(pop, fitness, t_size, rng)

                if rng.uniform(0.0, 1.0) < pc:
                    c1, c2 = croisement_ox(p1, p2, rng)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                for enfant in (c1, c2):
                    if len(nouvelle_pop) >= pop_size:
                        break

                    # Mutation par échange (swap de 2 villes)
                    if rng.uniform(0.0, 1.0) < pm:
                        idx_a, idx_b = rng.choice(n_villes, size=2, replace=False)
                        enfant[idx_a], enfant[idx_b] = enfant[idx_b], enfant[idx_a]

                    # Vérification d'invariant
                    assert len(set(enfant)) == n_villes, "Invariant de permutation violé après mutation."

                    fit_enfant = compteur(enfant)
                    nouvelle_pop.append(enfant)
                    nouveaux_fits.append(fit_enfant)

            pop = nouvelle_pop
            fitness = np.array(nouveaux_fits)

    except BudgetDepasseException:
        pass

    return compteur.resultats()


# =============================================================================
# 3. Optimisation par Essaim Particulaire (PSO)
# =============================================================================

def pso(
    f: Callable[[np.ndarray], float],
    dim: int,
    bornes: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    w: float = 0.7,
    c1: float = 1.4,
    c2: float = 1.4,
    **kwargs: Any
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Optimisation par Essaim Particulaire (PSO).
    
    Formules du cours :
        v_i <- w * v_i + c1 * r1 * (pbest_i - x_i) + c2 * r2 * (gbest - x_i)
        v_i <- clip(v_i, -v_max, v_max) avec v_max = 0.2 * (upper - lower)
        x_i <- clip(x_i + v_i, lower, upper)
        
    Comportement théorique validé en cours :
        - w = 0.7 : régime convergent et stable.
        - w = 1.2 : régime divergent avec dispersion des particules.
        
    Retourne :
        (meilleure_position, meilleur_fitness, historique_par_eval)
    """
    dim, bornes, budget = valider_parametres_continus(dim, bornes, budget)
    pop_size = int(pop_size)
    if pop_size < 1:
        raise ValueError(f"pop_size doit être >= 1, reçu: {pop_size}")
    rng = np.random.default_rng(seed)
    compteur = CompteurEvaluations(f, budget)
    lower, upper = bornes
    v_max = 0.2 * (upper - lower)

    # 1. Initialisation des particules et vitesses
    pop = rng.uniform(lower, upper, size=(pop_size, dim))
    vel = rng.uniform(-v_max, v_max, size=(pop_size, dim))
    pbest = pop.copy()
    pbest_fit = np.full(pop_size, np.inf)

    try:
        for i in range(pop_size):
            pbest_fit[i] = compteur(pop[i])
    except BudgetDepasseException:
        return compteur.resultats()

    gbest_idx = np.argmin(pbest_fit)
    gbest = pbest[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    # 2. Boucle de déplacement de l'essaim
    try:
        while not compteur.est_epuise():
            for i in range(pop_size):
                r1 = rng.uniform(0.0, 1.0, size=dim)
                r2 = rng.uniform(0.0, 1.0, size=dim)

                # Actualisation de la vitesse
                vel[i] = (w * vel[i] 
                          + c1 * r1 * (pbest[i] - pop[i]) 
                          + c2 * r2 * (gbest - pop[i]))

                # Bornage des vitesses
                vel[i] = np.clip(vel[i], -v_max, v_max)

                # Déplacement et bornage spatial
                pop[i] = np.clip(pop[i] + vel[i], lower, upper)

                # Évaluation
                fit = compteur(pop[i])

                # Actualisation pbest et gbest
                if fit < pbest_fit[i]:
                    pbest[i] = pop[i].copy()
                    pbest_fit[i] = fit
                    if fit < gbest_fit:
                        gbest = pop[i].copy()
                        gbest_fit = fit

    except BudgetDepasseException:
        pass

    return compteur.resultats()


# =============================================================================
# 4. Algorithme de Colonie de Fourmis (ACO)
# =============================================================================

def aco_tsp(
    D: np.ndarray,
    budget: int,
    seed: int = 42,
    n_ants: int = 20,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.1,
    Q: float = 1.0,
    **kwargs: Any
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Système de Colonie de Fourmis (ACO - Ant System) pour le TSP.
    
    Formules du cours :
        - Probabilité de transition : p_ij = (tau_ij^alpha * eta_ij^beta) / sum(...)
        - Visibilité heuristique : eta_ij = 1.0 / D_ij
        - Mise à jour des phéromones : tau_ij <- (1 - rho) * tau_ij + sum_k (Q / L_k)
        
    Invariant : chaque fourmi produit un circuit hamiltonien (tour fermé) valide.
    """
    D = valider_matrice_distances(D)
    n_ants = int(n_ants)
    if n_ants < 1:
        raise ValueError(f"n_ants doit être >= 1, reçu: {n_ants}")
    rng = np.random.default_rng(seed)
    n = len(D)

    def eval_tour(tour: np.ndarray) -> float:
        return longueur_tour(tour, D)

    compteur = CompteurEvaluations(eval_tour, budget)

    # Initialisation de la matrice de visibilité eta = 1 / D (avec protection diagonale)
    with np.errstate(divide='ignore'):
        eta = np.where(D > 0, 1.0 / D, 0.0)
    # eta^beta est invariante durant toute l'exécution : précalculée une seule fois.
    eta_beta = eta ** beta

    # Initialisation des traces de phéromones tau
    tau0 = 1.0 / (n * np.mean(D[D > 0]))
    tau = np.full((n, n), tau0)

    try:
        while not compteur.est_epuise():
            tours_generation: List[np.ndarray] = []
            longueurs_generation: List[float] = []
            # Attractivité constante au sein d'une génération avant la mise à jour des phéromones.
            attractiveness = (tau ** alpha) * eta_beta
            np.fill_diagonal(attractiveness, 0.0)

            for _ in range(n_ants):
                if compteur.est_epuise():
                    break

                # Construction du tour pour une fourmi
                ville_depart = int(rng.integers(0, n))
                visitees = [ville_depart]
                disponibles = np.ones(n, dtype=bool)
                disponibles[ville_depart] = False

                courante = ville_depart
                for _step in range(n - 1):
                    candidats = np.flatnonzero(disponibles)
                    poids = attractiveness[courante, candidats]
                    somme = float(poids.sum())

                    if somme <= 0.0 or not np.isfinite(somme):
                        suivante = int(candidats[int(rng.integers(len(candidats)))])
                    else:
                        cum = np.cumsum(poids)
                        # Clamping à len-1 pour se prémunir contre les erreurs d'arrondi flottant
                        # lorsque rng.random() * cum[-1] atteint exactement cum[-1].
                        idx = int(np.searchsorted(cum, rng.random() * float(cum[-1]), side="right"))
                        suivante = int(candidats[min(idx, len(candidats) - 1)])

                    visitees.append(suivante)
                    disponibles[suivante] = False
                    courante = suivante

                tour_ant = np.array(visitees, dtype=int)
                assert len(set(tour_ant)) == n, "Tour TSP incomplet ou invalide généré par une fourmi."

                longueur = compteur(tour_ant)
                tours_generation.append(tour_ant)
                longueurs_generation.append(longueur)

            # Évaporation globale des phéromones
            tau = (1.0 - rho) * tau

            # Dépôt des phéromones par les fourmis de la génération
            for tour_ant, longueur in zip(tours_generation, longueurs_generation):
                delta_tau = Q / longueur
                for i in range(n):
                    u = tour_ant[i]
                    v = tour_ant[(i + 1) % n]
                    tau[u, v] += delta_tau
                    tau[v, u] += delta_tau

            # Borne inférieure pour éviter l'atrophie complète
            tau = np.maximum(tau, 1e-12)

    except BudgetDepasseException:
        pass

    return compteur.resultats()


def aco_continu(
    f: Callable[[np.ndarray], float],
    dim: int,
    bornes: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    q: float = 0.5,
    xi: float = 0.85,
    **kwargs: Any
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Colonie de Fourmis pour domaines continus (ACO_R de Socha & Dorigo).

    Maintient une archive triée de K solutions pondérées par un noyau gaussien
    selon leur rang, puis échantillonne de nouvelles solutions autour d'une
    solution guide avec dispersion proportionnelle aux distances dans l'archive.

    Paramètres :
        f : Fonction objectif à minimiser f(x) -> float.
        dim : Dimension du problème.
        bornes : Tuple (min, max) définissant l'espace de recherche.
        budget : Nombre maximal d'évaluations de f.
        seed : Graine pseudo-aléatoire.
        pop_size : Taille K de l'archive de solutions (défaut 50).
        q : Paramètre de localité (plus q est petit, plus les meilleurs rangs dominent).
        xi : Taux d'évaporation / dispersion (défaut 0.85).

    Retourne :
        (meilleure_solution, meilleur_fitness, historique_par_eval)
    """
    dim, bornes, budget = valider_parametres_continus(dim, bornes, budget)
    pop_size = int(pop_size)
    if pop_size < 1:
        raise ValueError(f"pop_size doit être >= 1, reçu: {pop_size}")
    rng = np.random.default_rng(seed)
    compteur = CompteurEvaluations(f, budget)
    lower, upper = bornes
    k_archive = pop_size

    # Initialisation de l'archive
    archive = rng.uniform(lower, upper, size=(k_archive, dim))
    fitness = np.full(k_archive, np.inf)

    try:
        for i in range(k_archive):
            fitness[i] = compteur(archive[i])
    except BudgetDepasseException:
        return compteur.resultats()

    # Tri initial
    ordre = np.argsort(fitness)
    archive = archive[ordre]
    fitness = fitness[ordre]

    # Poids gaussiens des rangs
    rangs = np.arange(k_archive)
    poids = (1.0 / (q * k_archive * np.sqrt(2.0 * np.pi))) * np.exp(- (rangs**2) / (2.0 * (q**2) * (k_archive**2)))
    probs = poids / np.sum(poids)

    try:
        while not compteur.est_epuise():
            nouveaux = []
            nouveaux_fits = []

            for _ in range(k_archive):
                if compteur.est_epuise():
                    break

                guide_idx = rng.choice(k_archive, p=probs)
                guide = archive[guide_idx]

                if k_archive > 1:
                    sigma = xi * np.sum(np.abs(archive - guide), axis=0) / (k_archive - 1)
                else:
                    sigma = np.full(dim, 0.1 * (upper - lower))
                sigma = np.maximum(sigma, 1e-12)

                ant_pos = rng.normal(guide, sigma)
                ant_pos = np.clip(ant_pos, lower, upper)

                fit = compteur(ant_pos)
                nouveaux.append(ant_pos)
                nouveaux_fits.append(fit)

            if nouveaux:
                pop_comb = np.vstack([archive, np.array(nouveaux)])
                fits_comb = np.concatenate([fitness, np.array(nouveaux_fits)])
                meilleurs_indices = np.argsort(fits_comb)[:k_archive]
                archive = pop_comb[meilleurs_indices]
                fitness = fits_comb[meilleurs_indices]

    except BudgetDepasseException:
        pass

    return compteur.resultats()


# =============================================================================
# 5. Algorithme de Sélection Clonale (CLONALG)
# =============================================================================

def clonalg(
    f: Callable[[np.ndarray], float],
    dim: int,
    bornes: Tuple[float, float],
    budget: int,
    seed: int = 42,
    pop_size: int = 50,
    clone_factor: float = 0.2,
    beta: float = 1.0,
    replace_rate: float = 0.1,
    **kwargs: Any
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Algorithme de Sélection Clonale (CLONALG - Système Immunitaire Artificiel).
    
    Mécanismes :
        1. Les anticorps représentent les points candidats dans l'espace.
        2. Tri par affinité (fitness décroissant).
        3. Nombre de clones proportionnel au rang d'affinité.
        4. Hypermutation inversement proportionnelle à l'affinité :
           - Meilleur anticorps : mutation très fine (exploitation locale).
           - Anticorps moins performants : mutation large (exploration globale).
        5. Remplacement des moins performants par réédition des récepteurs (nouvelles solutions aléatoires).
    """
    dim, bornes, budget = valider_parametres_continus(dim, bornes, budget)
    pop_size = int(pop_size)
    if pop_size < 1:
        raise ValueError(f"pop_size doit être >= 1, reçu: {pop_size}")
    rng = np.random.default_rng(seed)
    compteur = CompteurEvaluations(f, budget)
    lower, upper = bornes
    etendue = upper - lower

    # 1. Répertoire initial d'anticorps
    pop = rng.uniform(lower, upper, size=(pop_size, dim))
    fitness = np.full(pop_size, np.inf)

    try:
        for i in range(pop_size):
            fitness[i] = compteur(pop[i])
    except BudgetDepasseException:
        return compteur.resultats()

    try:
        while not compteur.est_epuise():
            ordre = np.argsort(fitness)
            pop = pop[ordre]
            fitness = fitness[ordre]

            for i in range(pop_size):
                if compteur.est_epuise():
                    break

                rang = i + 1
                n_clones = max(1, int(round((beta * pop_size * clone_factor) / rang)))
                rang_norm = i / max(1, pop_size - 1)
                sigma = (0.01 + 0.19 * rang_norm) * etendue

                meilleur_clone = pop[i].copy()
                meilleur_clone_fit = fitness[i]

                for _ in range(n_clones):
                    if compteur.est_epuise():
                        break

                    clone = pop[i] + rng.normal(0.0, sigma, size=dim)
                    clone = np.clip(clone, lower, upper)
                    fit_clone = compteur(clone)

                    if fit_clone < meilleur_clone_fit:
                        meilleur_clone = clone.copy()
                        meilleur_clone_fit = fit_clone

                if meilleur_clone_fit < fitness[i]:
                    pop[i] = meilleur_clone
                    fitness[i] = meilleur_clone_fit

            # Édition des récepteurs : remplacement aléatoire de la fraction la moins adaptée
            n_remplace = max(1, int(round(replace_rate * pop_size)))
            for k in range(pop_size - n_remplace, pop_size):
                if compteur.est_epuise():
                    break
                nouvel_anticorps = rng.uniform(lower, upper, size=dim)
                fit_nouvel = compteur(nouvel_anticorps)
                pop[k] = nouvel_anticorps
                fitness[k] = fit_nouvel

    except BudgetDepasseException:
        pass

    return compteur.resultats()


# =============================================================================
# Dictionnaires de Routage et Adaptateurs
# =============================================================================

# Dictionnaire standard des algorithmes continus
ALGOS_CONTINUS: Dict[str, Callable] = {
    "GA": algo_genetique,
    "PSO": pso,
    "ACO": aco_continu,
    "CLONALG": clonalg
}

# Dictionnaire des algorithmes sur le TSP
ALGOS_TSP: Dict[str, Callable] = {
    "GA_TSP": algo_genetique_tsp,
    "ACO_TSP": aco_tsp
}


# =============================================================================
# 6. Comparateur Multi-Algorithmes & Utilitaires Réutilisables (S2 / S3)
# =============================================================================

def _resoudre_optimiseurs(
    optimiseurs: Union[Dict[str, Callable], Iterable[str]]
) -> Dict[str, Callable]:
    """Normalise un dictionnaire ou une séquence de noms d'optimiseurs."""
    if isinstance(optimiseurs, dict):
        if not optimiseurs:
            raise ValueError("Le dictionnaire d'optimiseurs ne peut pas être vide.")
        return dict(optimiseurs)

    catalogue = {**ALGOS_CONTINUS, **ALGOS_TSP}
    resolus: Dict[str, Callable] = {}
    for nom in optimiseurs:
        cle = str(nom).upper()
        if cle not in catalogue:
            raise ValueError(f"Algorithme inconnu '{nom}', choisir parmi {list(catalogue)}.")
        resolus[cle] = catalogue[cle]
    if not resolus:
        raise ValueError("La liste d'optimiseurs ne peut pas être vide.")
    return resolus


def _resoudre_probleme(spec: Any) -> Dict[str, Any]:
    """Normalise la définition d'un problème continu ou TSP pour `comparer`."""
    if isinstance(spec, np.ndarray):
        return {"type": "tsp", "D": valider_matrice_distances(spec)}

    if isinstance(spec, str):
        nom_f = spec.lower()
        if nom_f not in FONCTIONS_CONTINUES:
            raise ValueError(f"Fonction inconnue '{spec}', choisir parmi {list(FONCTIONS_CONTINUES)}.")
        return {
            "type": "continu",
            "f": FONCTIONS_CONTINUES[nom_f],
            "dim": 5,
            "bornes": DEFAULT_BOUNDS[nom_f],
        }

    if isinstance(spec, tuple):
        if len(spec) == 2:
            func_or_name, dim = spec
            bornes = None
        elif len(spec) == 3:
            func_or_name, dim, bornes = spec
        else:
            raise ValueError(f"Spécification tuple invalide: {spec}")
        return _resoudre_probleme({"fonction": func_or_name, "dim": dim, "bornes": bornes})

    if isinstance(spec, dict):
        if "D" in spec:
            return {"type": "tsp", "D": valider_matrice_distances(spec["D"])}
        if "nb_villes" in spec:
            seed_inst = int(spec.get("seed_instance", 42))
            _, D = generer_instance_tsp(n_villes=int(spec["nb_villes"]), seed=seed_inst)
            return {"type": "tsp", "D": D}

        func_or_name = spec.get("fonction", spec.get("f"))
        if func_or_name is None:
            raise ValueError(f"Spécification de problème incomplète: {spec}")
        if isinstance(func_or_name, str):
            nom_f = func_or_name.lower()
            if nom_f not in FONCTIONS_CONTINUES:
                raise ValueError(f"Fonction inconnue '{func_or_name}', choisir parmi {list(FONCTIONS_CONTINUES)}.")
            f = FONCTIONS_CONTINUES[nom_f]
            bornes = spec.get("bornes") or DEFAULT_BOUNDS[nom_f]
        elif callable(func_or_name):
            f = func_or_name
            bornes = spec.get("bornes")
            if bornes is None:
                raise ValueError("Les bornes doivent être fournies pour une fonction personnalisée.")
        else:
            raise ValueError(f"Fonction invalide dans la spécification: {func_or_name}")

        dim = int(spec.get("dim", 5))
        dim, bornes, _ = valider_parametres_continus(dim, bornes, 1)
        return {"type": "continu", "f": f, "dim": dim, "bornes": bornes}

    raise ValueError(f"Format de problème non supporté: {type(spec).__name__}")


def _resoudre_problemes(
    problemes: Union[Dict[str, Any], Iterable[str]]
) -> Dict[str, Dict[str, Any]]:
    """Normalise un dictionnaire ou une séquence de problèmes."""
    if isinstance(problemes, dict):
        if not problemes:
            raise ValueError("Le dictionnaire de problèmes ne peut pas être vide.")
        return {str(nom): _resoudre_probleme(spec) for nom, spec in problemes.items()}

    resolus: Dict[str, Dict[str, Any]] = {}
    for nom in problemes:
        resolus[str(nom)] = _resoudre_probleme(nom)
    if not resolus:
        raise ValueError("La liste de problèmes ne peut pas être vide.")
    return resolus


def comparer(
    optimiseurs: Union[Dict[str, Callable], Iterable[str]],
    problemes: Union[Dict[str, Any], Iterable[str]],
    budget: int,
    graines: Union[Iterable[int], int]
) -> pd.DataFrame:
    """
    Exécute une campagne comparative rigoureuse entre optimiseurs sur un ensemble
    de problèmes sous budget d'évaluations identique et sur plusieurs graines.

    Paramètres :
        optimiseurs : Dictionnaire {nom: fonction_algo} ou liste de noms (ex. ["PSO", "GA"]).
        problemes   : Dictionnaire {nom_probleme: spec} ou liste de noms de fonctions
                      (ex. {"sphere_5d": ("sphere", 5, (-100, 100)), "tsp_20": D}).
        budget      : Nombre maximal d'évaluations par exécution.
        graines     : Liste/itérable de graines (ou entier N interprété comme range(N)).

    Retourne :
        pd.DataFrame avec colonnes :
            ["algo", "probleme", "graine", "meilleure_valeur", "historique_convergence"]
    """
    budget_int = int(budget)
    if budget_int < 1:
        raise ValueError(f"Le budget doit être strictement positif, reçu: {budget}")

    liste_graines = list(range(int(graines))) if isinstance(graines, (int, np.integer)) else [int(g) for g in graines]
    if not liste_graines:
        raise ValueError("La liste de graines ne peut pas être vide.")

    algos = _resoudre_optimiseurs(optimiseurs)
    probs = _resoudre_problemes(problemes)

    lignes: List[Dict[str, Any]] = []
    for nom_prob, prob in probs.items():
        for nom_algo, algo_fn in algos.items():
            for seed in liste_graines:
                if prob["type"] == "tsp":
                    _, meilleur_val, hist = algo_fn(prob["D"], budget=budget_int, seed=seed)
                else:
                    _, meilleur_val, hist = algo_fn(
                        prob["f"],
                        prob["dim"],
                        prob["bornes"],
                        budget=budget_int,
                        seed=seed,
                    )
                lignes.append({
                    "algo": str(nom_algo),
                    "probleme": str(nom_prob),
                    "graine": int(seed),
                    "meilleure_valeur": float(meilleur_val),
                    "historique_convergence": [float(v) for v in hist],
                })

    return pd.DataFrame(
        lignes,
        columns=["algo", "probleme", "graine", "meilleure_valeur", "historique_convergence"],
    )


def calculer_statistiques(valeurs: Sequence[float]) -> Dict[str, float]:
    """Calcule moyenne, médiane, pire cas et écart-type en types Python natifs."""
    arr = np.asarray(valeurs, dtype=float)
    if arr.size == 0:
        raise ValueError("Impossible de calculer des statistiques sur une séquence vide.")
    return {
        "moyenne": float(np.mean(arr)),
        "mediane": float(np.median(arr)),
        "pire": float(np.max(arr)),
        "ecart_type": float(np.std(arr)),
    }


def resumer_comparaison(df: pd.DataFrame) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Agrège un DataFrame produit par `comparer` par problème puis par algorithme."""
    resume: Dict[str, Dict[str, Dict[str, float]]] = {}
    for (probleme, algo), groupe in df.groupby(["probleme", "algo"], sort=False):
        resume.setdefault(str(probleme), {})[str(algo)] = calculer_statistiques(
            groupe["meilleure_valeur"].tolist()
        )
    return resume


def executer_optimisation(
    algo: str,
    fonction: str,
    dim: int,
    budget: int,
    seed: int = 42,
    bornes: Optional[Tuple[float, float]] = None,
    **kwargs: Any
) -> Dict[str, Any]:
    """Point d'entrée réutilisable (types Python natifs) pour un solveur continu."""
    nom_algo = str(algo).upper()
    nom_func = str(fonction).lower()
    if nom_algo not in ALGOS_CONTINUS:
        raise ValueError(f"Algorithme inconnu '{algo}', choisir parmi {list(ALGOS_CONTINUS)}.")
    if nom_func not in FONCTIONS_CONTINUES:
        raise ValueError(f"Fonction inconnue '{fonction}', choisir parmi {list(FONCTIONS_CONTINUES)}.")

    bornes_eff = DEFAULT_BOUNDS[nom_func] if bornes is None else bornes
    dim_val, bornes_val, budget_val = valider_parametres_continus(dim, bornes_eff, budget)
    sol, meilleur, hist = ALGOS_CONTINUS[nom_algo](
        FONCTIONS_CONTINUES[nom_func],
        dim_val,
        bornes_val,
        budget_val,
        seed=int(seed),
        **kwargs,
    )
    return {
        "algo": nom_algo,
        "fonction": nom_func,
        "dim": dim_val,
        "budget": budget_val,
        "seed": int(seed),
        "meilleure_valeur": float(meilleur),
        "meilleure_solution": [float(v) for v in sol],
        "nb_evaluations": len(hist),
    }


def executer_tsp(
    nb_villes: int,
    budget: int,
    seed: int = 42,
    algo: str = "GA_TSP",
    **kwargs: Any
) -> Dict[str, Any]:
    """Point d'entrée réutilisable (types Python natifs) pour un solveur TSP."""
    nom_algo = str(algo).upper()
    if nom_algo not in ALGOS_TSP:
        raise ValueError(f"Algorithme TSP inconnu '{algo}', choisir parmi {list(ALGOS_TSP)}.")
    budget_int = int(budget)
    if budget_int < 1:
        raise ValueError(f"Le budget doit être strictement positif, reçu: {budget}")

    _, D = generer_instance_tsp(n_villes=int(nb_villes), seed=int(seed))
    tour, longueur, hist = ALGOS_TSP[nom_algo](D, budget_int, seed=int(seed), **kwargs)
    return {
        "algo": nom_algo,
        "nb_villes": int(nb_villes),
        "budget": budget_int,
        "seed": int(seed),
        "longueur": float(longueur),
        "tour": [int(v) for v in tour],
        "nb_evaluations": len(hist),
    }


def calculer_mann_whitney(valeurs_a: Sequence[float], valeurs_b: Sequence[float]) -> Dict[str, Any]:
    """
    Exécute un test bilatéral de Mann-Whitney entre deux échantillons de fitness.

    Retourne un dictionnaire en types Python natifs (sérialisable en JSON) :
        mediane_a, mediane_b, u_stat, p_value, significatif (p_value < 0.05).
    """
    from scipy.stats import mannwhitneyu

    arr_a = np.asarray(valeurs_a, dtype=float)
    arr_b = np.asarray(valeurs_b, dtype=float)
    if arr_a.size == 0 or arr_b.size == 0:
        raise ValueError("Les échantillons pour Mann-Whitney ne peuvent pas être vides.")

    # Évite une p-value NaN ou indéfinie lorsque tous les tirages sont strictement égaux.
    if np.allclose(arr_a, arr_b) and np.allclose(arr_a, arr_a[0]):
        stat, p_val = 0.0, 1.0
    else:
        res = mannwhitneyu(arr_a, arr_b, alternative="two-sided")
        stat = float(res.statistic)
        p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    return {
        "mediane_a": float(np.median(arr_a)),
        "mediane_b": float(np.median(arr_b)),
        "u_stat": stat,
        "p_value": p_val,
        "significatif": bool(p_val < 0.05),
    }


def executer_comparaison_tsp(
    nb_villes: int,
    budget: int,
    nb_graines: int = 10,
    seed_instance: int = 42,
) -> Dict[str, Any]:
    """Compare GA_TSP et ACO_TSP face à Plus Proche Voisin sur une instance TSP fixée."""
    _, D = generer_instance_tsp(n_villes=int(nb_villes), seed=int(seed_instance))
    _, longueur_ppv = plus_proche_voisin(D, depart=0)
    df_tsp = comparer(
        optimiseurs=ALGOS_TSP,
        problemes={f"tsp_{int(nb_villes)}": D},
        budget=int(budget),
        graines=range(int(nb_graines)),
    )
    resume = resumer_comparaison(df_tsp)[f"tsp_{int(nb_villes)}"]
    return {
        "nb_villes": int(nb_villes),
        "budget": int(budget),
        "nb_graines": int(nb_graines),
        "seed_instance": int(seed_instance),
        "reference_plus_proche_voisin": float(longueur_ppv),
        "resultats": resume,
    }


def etude_sensibilite(
    optimiseur: Union[str, Callable],
    probleme: Any,
    configurations: Sequence[Tuple[str, Dict[str, Any]]],
    budget: int,
    graines: Union[Iterable[int], int],
) -> pd.DataFrame:
    """
    Exécute une étude de sensibilité paramétrique pour un algorithme et un problème donnés.

    Paramètres :
        optimiseur     : Nom d'algorithme (ex. "PSO", "ACO_TSP", "GA") ou callable.
        probleme       : Spécification acceptée par `_resoudre_probleme` (ex. ("rastrigin", 5) ou matrice D).
        configurations : Liste de couples (label, dict_hyperparametres), ex. [("w=0.7", {"w": 0.7})].
        budget         : Budget maximal d'évaluations.
        graines        : Graines d'évaluation.

    Retourne :
        pd.DataFrame avec colonnes :
            ["configuration", "algo", "graine", "meilleure_valeur", "historique_convergence"]
    """
    budget_int = int(budget)
    if budget_int < 1:
        raise ValueError(f"Le budget doit être strictement positif, reçu: {budget}")
    liste_graines = list(range(int(graines))) if isinstance(graines, (int, np.integer)) else [int(g) for g in graines]
    if not liste_graines:
        raise ValueError("La liste de graines ne peut pas être vide.")

    if callable(optimiseur):
        nom_algo = getattr(optimiseur, "__name__", "custom")
        algo_fn = optimiseur
    else:
        catalogue = {**ALGOS_CONTINUS, **ALGOS_TSP}
        cle = str(optimiseur).upper()
        if cle not in catalogue:
            raise ValueError(f"Algorithme inconnu '{optimiseur}', choisir parmi {list(catalogue)}.")
        nom_algo = cle
        algo_fn = catalogue[cle]

    prob = _resoudre_probleme(probleme)
    lignes: List[Dict[str, Any]] = []
    for label, params in configurations:
        for seed in liste_graines:
            if prob["type"] == "tsp":
                _, val, hist = algo_fn(prob["D"], budget=budget_int, seed=seed, **params)
            else:
                _, val, hist = algo_fn(
                    prob["f"],
                    prob["dim"],
                    prob["bornes"],
                    budget=budget_int,
                    seed=seed,
                    **params,
                )
            lignes.append({
                "configuration": str(label),
                "algo": str(nom_algo),
                "graine": int(seed),
                "meilleure_valeur": float(val),
                "historique_convergence": [float(v) for v in hist],
            })

    return pd.DataFrame(
        lignes,
        columns=["configuration", "algo", "graine", "meilleure_valeur", "historique_convergence"],
    )
