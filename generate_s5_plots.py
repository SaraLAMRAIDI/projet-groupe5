"""
generate_s5_plots.py - Génération de l'ensemble des figures expérimentales (Semaine 5).
Rôle : Membre B (Quant / Python)

Exécute les campagnes (10 graines, dims 2/5/10, TSP 20 et 50 villes, études de sensibilité)
et enregistre les courbes de convergence médianes avec quartiles et les boxplots dans
`docs/figures_s5/`.
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
OUT_DIR = os.path.join(ROOT_DIR, "docs", "figures_s5")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from agent_tp_sma import (
    ALGOS_CONTINUS,
    ALGOS_TSP,
    comparer,
    etude_sensibilite,
    generer_instance_tsp,
    plus_proche_voisin,
)
from plots import (
    tracer_grille_convergences,
    tracer_boxplots,
    tracer_tsp_comparaison,
    tracer_sensibilite,
)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    graines = list(range(10))
    budget_continu = 3000
    budget_tsp = 2000

    # 1. Fonctions continues : Sphere, Rastrigin, Rosenbrock en dimensions 2, 5 et 10
    problemes_continus = {}
    for func in ("sphere", "rastrigin", "rosenbrock"):
        for dim in (2, 5, 10):
            problemes_continus[f"{func}_d{dim}"] = (func, dim)

    print("1/5 Exécution benchmarks continus (10 graines, dims 2/5/10)...")
    df_cont = comparer(ALGOS_CONTINUS, problemes_continus, budget=budget_continu, graines=graines)

    for func, nom_aff in (("sphere", "Sphère"), ("rastrigin", "Rastrigin"), ("rosenbrock", "Rosenbrock")):
        probs_func = [f"{func}_d2", f"{func}_d5", f"{func}_d10"]
        out_conv = os.path.join(OUT_DIR, f"convergence_{func}_dims_2_5_10.png")
        tracer_grille_convergences(
            df_cont,
            problemes=probs_func,
            titre=f"Convergence médiane [25%, 75%] — {nom_aff} (10 graines, budget={budget_continu})",
            save_path=out_conv,
            log_scale=True,
            ncols=3,
        )
        print(f"  [OK] {out_conv}")

    out_box = os.path.join(OUT_DIR, "boxplots_continu_dims_2_5_10.png")
    tracer_boxplots(
        df_cont,
        problemes=list(problemes_continus.keys()),
        titre=f"Boxplots comparatifs — Fonctions continues (dims 2, 5, 10 — 10 graines, budget={budget_continu})",
        save_path=out_box,
        log_scale=True,
        ncols=3,
    )
    print(f"  [OK] {out_box}")

    # 2. TSP : 20 et 50 villes vs Plus Proche Voisin
    print("2/5 Exécution benchmark TSP (20 et 50 villes, 10 graines)...")
    _, D20 = generer_instance_tsp(20, seed=42)
    _, D50 = generer_instance_tsp(50, seed=42)
    _, ppv20 = plus_proche_voisin(D20, depart=0)
    _, ppv50 = plus_proche_voisin(D50, depart=0)

    df_tsp = comparer(
        ALGOS_TSP,
        {"TSP 20 villes": D20, "TSP 50 villes": D50},
        budget=budget_tsp,
        graines=graines,
    )
    out_tsp = os.path.join(OUT_DIR, "tsp_20_et_50_villes_benchmark.png")
    tracer_tsp_comparaison(
        df_tsp,
        references_ppv={"TSP 20 villes": ppv20, "TSP 50 villes": ppv50},
        titre=f"Banc d'essai TSP — 20 et 50 villes (10 graines, budget={budget_tsp})",
        save_path=out_tsp,
    )
    print(f"  [OK] {out_tsp}")

    # 3. Sensibilité PSO : w et (c1, c2)
    print("3/5 Étude de sensibilité PSO (w, c1, c2)...")
    configs_pso_w = [
        ("w=0.4", {"w": 0.4, "c1": 1.4, "c2": 1.4}),
        ("w=0.7 (réf)", {"w": 0.7, "c1": 1.4, "c2": 1.4}),
        ("w=0.9", {"w": 0.9, "c1": 1.4, "c2": 1.4}),
        ("w=1.2 (div)", {"w": 1.2, "c1": 1.4, "c2": 1.4}),
    ]
    df_pso_w = etude_sensibilite("PSO", ("rastrigin", 5), configs_pso_w, budget=2500, graines=graines)
    out_pso_w = os.path.join(OUT_DIR, "sensibilite_pso_w.png")
    tracer_sensibilite(
        df_pso_w,
        titre="Sensibilité PSO à l'inertie w (Rastrigin dim=5, 10 graines)",
        save_path=out_pso_w,
        log_scale=True,
    )
    print(f"  [OK] {out_pso_w}")

    configs_pso_c = [
        ("c1=0.5, c2=0.5", {"w": 0.7, "c1": 0.5, "c2": 0.5}),
        ("c1=1.4, c2=1.4 (réf)", {"w": 0.7, "c1": 1.4, "c2": 1.4}),
        ("c1=2.0, c2=1.0", {"w": 0.7, "c1": 2.0, "c2": 1.0}),
        ("c1=1.0, c2=2.0", {"w": 0.7, "c1": 1.0, "c2": 2.0}),
    ]
    df_pso_c = etude_sensibilite("PSO", ("rastrigin", 5), configs_pso_c, budget=2500, graines=graines)
    out_pso_c = os.path.join(OUT_DIR, "sensibilite_pso_c1_c2.png")
    tracer_sensibilite(
        df_pso_c,
        titre="Sensibilité PSO aux coefficients cognitif/social (c1, c2) (Rastrigin dim=5, 10 graines)",
        save_path=out_pso_c,
        log_scale=True,
    )
    print(f"  [OK] {out_pso_c}")

    # 4. Sensibilité ACO TSP : rho sur 20 vs 50 villes, et (alpha, beta) sur 50 villes
    print("4/5 Étude de sensibilité ACO TSP (rho sur 20 vs 50 villes, alpha/beta)...")
    configs_aco_rho = [
        ("rho=0.05", {"rho": 0.05}),
        ("rho=0.10 (réf)", {"rho": 0.10}),
        ("rho=0.50", {"rho": 0.50}),
        ("rho=0.90", {"rho": 0.90}),
    ]
    df_aco_rho20 = etude_sensibilite("ACO_TSP", D20, configs_aco_rho, budget=1500, graines=graines)
    out_aco_rho20 = os.path.join(OUT_DIR, "sensibilite_aco_rho_20villes.png")
    tracer_sensibilite(
        df_aco_rho20,
        titre="Sensibilité ACO_TSP à l'évaporation rho — 20 villes (10 graines)",
        save_path=out_aco_rho20,
        log_scale=False,
        reference_line=(ppv20, "PPV"),
    )
    print(f"  [OK] {out_aco_rho20}")

    df_aco_rho50 = etude_sensibilite("ACO_TSP", D50, configs_aco_rho, budget=1500, graines=graines)
    out_aco_rho50 = os.path.join(OUT_DIR, "sensibilite_aco_rho_50villes.png")
    tracer_sensibilite(
        df_aco_rho50,
        titre="Sensibilité ACO_TSP à l'évaporation rho — 50 villes (10 graines)",
        save_path=out_aco_rho50,
        log_scale=False,
        reference_line=(ppv50, "PPV"),
    )
    print(f"  [OK] {out_aco_rho50}")

    configs_aco_ab = [
        ("alpha=0.5, beta=2.0", {"alpha": 0.5, "beta": 2.0}),
        ("alpha=1.0, beta=2.0 (réf)", {"alpha": 1.0, "beta": 2.0}),
        ("alpha=1.0, beta=5.0", {"alpha": 1.0, "beta": 5.0}),
        ("alpha=2.0, beta=1.0", {"alpha": 2.0, "beta": 1.0}),
    ]
    df_aco_ab50 = etude_sensibilite("ACO_TSP", D50, configs_aco_ab, budget=1500, graines=graines)
    out_aco_ab50 = os.path.join(OUT_DIR, "sensibilite_aco_alpha_beta_50villes.png")
    tracer_sensibilite(
        df_aco_ab50,
        titre="Sensibilité ACO_TSP à (alpha, beta) — 50 villes (10 graines)",
        save_path=out_aco_ab50,
        log_scale=False,
        reference_line=(ppv50, "PPV"),
    )
    print(f"  [OK] {out_aco_ab50}")

    # 5. Sensibilité GA : taille de population
    print("5/5 Étude de sensibilité GA (pop_size)...")
    configs_ga_pop = [
        ("pop_size=20", {"pop_size": 20}),
        ("pop_size=50 (réf)", {"pop_size": 50}),
        ("pop_size=100", {"pop_size": 100}),
    ]
    df_ga_pop = etude_sensibilite("GA", ("rastrigin", 5), configs_ga_pop, budget=2500, graines=graines)
    out_ga_pop = os.path.join(OUT_DIR, "sensibilite_ga_pop_size.png")
    tracer_sensibilite(
        df_ga_pop,
        titre="Sensibilité GA à la taille de population (Rastrigin dim=5, 10 graines)",
        save_path=out_ga_pop,
        log_scale=True,
    )
    print(f"  [OK] {out_ga_pop}")
    print("\n[OK] Toutes les figures S5 ont été générées avec succès dans docs/figures_s5/ !")


if __name__ == "__main__":
    main()
