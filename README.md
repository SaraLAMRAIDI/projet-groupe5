# Projet 5 : Optimisation Multi-Agents (Banc d'Essai)

Banc d'essai comparatif de métaheuristiques bio-inspirées et d'intelligence distribuée :
- **PSO** (*Particle Swarm Optimization* - Essaim Particulaire)
- **ACO** (*Ant Colony Optimization* - Colonie de Fourmis continue $\text{ACO}_\mathbb{R}$ et combinatoire Ant System)
- **CLONALG** (*Clonal Selection Algorithm* - Système Immunitaire Artificiel)
- **GA** (*Genetic Algorithm* - Algorithme Génétique continu BLX-$\alpha$ et combinatoire TSP OX)

---

## 👥 Équipe Projet
- **Membre A :** Chef de Projet / Théorie & Modélisation
- **Membre B :** Leila Khezaz (Développeur Quant / Python — Noyau d'Évaluation, Métaheuristiques & Benchmarks)
- **Membre C :** Sara Lamraidi (Développeur Agent IA / LangChain & Intégration Outils)
- **Membre D :** Testeur / Expérimentateur & Bancs d'Essai

---

## 📁 Structure du Dépôt

```
.
├── src/                          # Code source modulaire
│   ├── __init__.py               # Package Python src
│   ├── optim_core.py             # Fonctions continues, utilitaires TSP et CompteurEvaluations (budget strict)
│   ├── algos.py                  # Métaheuristiques (GA, PSO, ACO, CLONALG, TSP), comparer(), sensibilité & stats
│   ├── agent_tp_sma.py           # Façade réutilisable exposée aux outils LangChain et protocoles
│   ├── plots.py                  # Courbes de convergence médianes, boxplots, TSP et sensibilité (S5)
│   ├── optimizers.py             # Adaptateur de compatibilité vers algos.py
│   ├── fitness_functions.py      # Adaptateur de compatibilité vers optim_core.py
│   ├── tools_optimisation.py     # Outils LangChain (@tool) avec plafonds de sécurité et JSON natif
│   └── agent_optimisation.py     # Agent LangChain / Ollama (llama3.1) et validation d'entrée
├── tests_b/                      # Suite de validation Membre B
│   ├── test_algos.py             # Invariants GA, PSO, ACO, CLONALG, TSP (20 & 50 villes) et comparer()
│   ├── test_optim_core.py        # Minima globaux, arrêt strict au budget, TSP et validations
│   └── test_plots_and_s4.py      # Tests des helpers S4 et de la génération de figures S5
├── tests/                        # Tests d'intégration et tests agent
│   ├── test_quant.py             # Tests de validation fonctionnelle
│   ├── test_hors_ligne.py        # Tests hors-ligne des outils LangChain
│   └── test_agent.py             # Tests de l'agent avec faux modèle et garde-fous
├── notebooks/                    # Notebooks Jupyter
│   ├── notebook_s2.ipynb         # Validation complète Semaine 2 de bout en bout
│   └── 02_outils_agent.ipynb     # Démonstration des outils agents
├── docs/                         # Documentation technique, traces et figures
│   ├── HANDOFF_NOTES.md          # Notes de transmission (hyperparamètres, formules, outils)
│   ├── format_json_outils.md     # Contrat JSON des outils LangChain
│   ├── traces_agent_s4.md        # Traces d'exécution agent (S4)
│   ├── evaluation_agent_s5.md    # Évaluation expérimentale de l'agent (S5)
│   └── figures_s5/               # Courbes de convergence, boxplots et sensibilité (10 graines)
├── build_and_run_notebook.py     # Génération et exécution de notebooks/notebook_s2.ipynb
├── generate_s5_plots.py          # Génération de l'ensemble des figures S5 dans docs/figures_s5/
├── pytest.ini                    # Configuration pytest (pythonpath = src)
└── requirements.txt              # Dépendances logicielles du projet
```

---

## 🚀 Installation & Exécution

### 1. Installation des dépendances
```bash
pip install -r requirements.txt
```

### 2. Exécution des tests unitaires
```bash
pytest tests_b/ tests/test_quant.py -v
```

### 3. Exécution du banc d'essai S2 et génération des figures S5
```bash
python build_and_run_notebook.py
python generate_s5_plots.py
```
