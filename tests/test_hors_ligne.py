from tools_optimisation import (
    optimiser,
    comparer_optimiseurs,
    optimiser_tsp,
    mann_whitney_optimiseurs,
)

def test_comparer():
    r = comparer_optimiseurs.invoke({"fonction": "rastrigin", "dim": 5,
                                     "budget": 1000, "nb_graines": 3})
    assert set(r["resultats"]) == {"PSO", "ACO", "CLONALG", "GA"}

def test_plafond():
    r = comparer_optimiseurs.invoke({"fonction": "sphere", "dim": 2,
                                     "budget": 10**9, "nb_graines": 2})
    assert r["budget"] == 20000

def test_mann_whitney():
    r = mann_whitney_optimiseurs.invoke({"fonction": "sphere", "dim": 2, "budget": 1000,
                                         "nb_graines": 5, "algo_a": "PSO", "algo_b": "GA"})
    assert 0.0 <= r["p_value"] <= 1.0
    

def test_optimiser():
    resultat = optimiser.invoke({
        "algo": "PSO",
        "fonction": "sphere",
        "dim": 2,
        "budget": 500,
        "seed": 0
    })

    assert "erreur" not in resultat
    assert resultat["algo"] == "PSO"
    assert resultat["fonction"] == "sphere"
    assert resultat["budget"] == 500
    assert resultat["meilleure_valeur"] >= 0


def test_dimension_invalide():
    resultat = optimiser.invoke({
        "algo": "PSO",
        "fonction": "sphere",
        "dim": 0,
        "budget": 500,
        "seed": 0
    })

    assert "erreur" in resultat


def test_rosenbrock_dimension_invalide():
    resultat = optimiser.invoke({
        "algo": "PSO",
        "fonction": "rosenbrock",
        "dim": 1,
        "budget": 500,
        "seed": 0
    })

    assert "erreur" in resultat


def test_budget_invalide():
    resultat = optimiser.invoke({
        "algo": "PSO",
        "fonction": "sphere",
        "dim": 2,
        "budget": 0,
        "seed": 0
    })

    assert "erreur" in resultat


def test_graines_invalides():
    resultat = comparer_optimiseurs.invoke({
        "fonction": "sphere",
        "dim": 2,
        "budget": 500,
        "nb_graines": 0
    })

    assert "erreur" in resultat


def test_tsp_ga():
    resultat = optimiser_tsp.invoke({
        "nb_villes": 20,
        "budget": 500,
        "seed": 42,
        "algo": "GA_TSP"
    })

    assert "erreur" not in resultat
    assert resultat["algo"] == "GA_TSP"
    assert resultat["longueur"] > 0
    assert resultat["nb_evaluations"] <= 500


def test_tsp_aco():
    resultat = optimiser_tsp.invoke({
        "nb_villes": 20,
        "budget": 500,
        "seed": 42,
        "algo": "ACO_TSP"
    })

    assert "erreur" not in resultat
    assert resultat["algo"] == "ACO_TSP"
    assert resultat["longueur"] > 0
    assert resultat["nb_evaluations"] <= 500


def test_comparaison_tsp():
    resultat = optimiser_tsp.invoke({
        "nb_villes": 20,
        "budget": 500,
        "seed": 42,
        "comparer": True,
        "nb_graines": 3
    })

    assert "erreur" not in resultat
    assert "GA_TSP" in resultat["resultats"]
    assert "ACO_TSP" in resultat["resultats"]
    assert resultat["reference_plus_proche_voisin"] > 0
    assert resultat["nb_graines"] == 3


def test_tsp_villes_invalides():
    resultat = optimiser_tsp.invoke({
        "nb_villes": 1,
        "budget": 500,
        "seed": 42
    })

    assert "erreur" in resultat


def test_tsp_budget_invalide():
    resultat = optimiser_tsp.invoke({
        "nb_villes": 20,
        "budget": 0,
        "seed": 42
    })

    assert "erreur" in resultat


def test_tsp_algo_inconnu():
    resultat = optimiser_tsp.invoke({
        "nb_villes": 20,
        "budget": 500,
        "seed": 42,
        "algo": "XYZ"
    })

    assert "erreur" in resultat
