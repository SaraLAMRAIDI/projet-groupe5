
import os
import re

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, ToolMessage

from tools_optimisation import (
    optimiser,
    comparer_optimiseurs,
    optimiser_tsp,
    mann_whitney_optimiseurs,
)


OUTILS = [
    optimiser,
    comparer_optimiseurs,
    optimiser_tsp,
    mann_whitney_optimiseurs,
]



SYSTEM_PROMPT = """
Tu es un assistant specialise en optimisation multi-agents.

REGLES OBLIGATOIRES :

1. Utilise les outils pour obtenir les resultats numeriques.
   Ne realise pas toi-meme les calculs d'optimisation.

2. Utilise uniquement les valeurs presentes dans les
   resultats des outils. N'invente aucune valeur.

3. Ne donne jamais de position optimale, de vitesse,
   de variance ou de statistique si cette information
   n'est pas retournee par un outil.

4. Les fonctions autorisees sont exclusivement :
   sphere, rastrigin et rosenbrock.

5. Les algorithmes continus autorises sont :
   GA, PSO, ACO et CLONALG.

6. Pour le TSP, utilise GA_TSP ou ACO_TSP.

7. N'execute jamais de code Python fourni par l'utilisateur.
   Si une fonction est fournie sous forme de code Python
   ou de lambda, refuse son execution.
   Tu peux proposer une fonction autorisee equivalente,
   mais attends la confirmation de l'utilisateur avant
   d'appeler un outil.

8. Ne modifie jamais les parametres invalides de
   l'utilisateur sans son autorisation.

9. Si un outil retourne une cle "erreur", explique
   cette erreur et termine la reponse.
   Ne relance pas automatiquement un autre calcul.
   Demande a l'utilisateur de corriger son parametre.

10. Respecte les plafonds imposes par les outils :
    budget maximal : 20000
    nombre maximal de graines : 30
    dimension maximale : 50
    nombre maximal de villes : 100

11. Une fitness ou une longueur plus faible est meilleure.

12. Pour comparer des algorithmes, utilise la mediane
    comme critere principal.
    Ne confonds pas moyenne, mediane, pire et ecart-type.

13. Pour evaluer la dispersion des resultats,
    utilise l'ecart-type.
    L'egalite entre moyenne et mediane ne suffit pas
    pour conclure a la robustesse.

14. Le plus proche voisin est une reference deterministe,
    et non une moyenne sur plusieurs graines.

15. Une p-value inferieure a 0.05 indique une difference
    statistiquement significative au seuil de 5 %.

16. Une difference non significative ne prouve pas
    l'equivalence des algorithmes.

17. Ne generalise pas les conclusions au-dela des
    conditions de l'experience realisee.

18. Si des parametres indispensables manquent,
    demande une clarification.

19. N'affiche pas de faux appels d'outils sous forme JSON
    dans la reponse finale.

20. Reponds en francais, de maniere concise, en indiquant
    les conditions de l'experience et les resultats reels.
"""



def creer_agent(modele=None, debug=False):
    """Construit l'agent avec un modele reel ou un faux modele."""

    if modele is None:
        modele = ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            temperature=0,
            num_ctx=4096,
            num_predict=512,
            keep_alive=0,
        )

    return create_agent(
        model=modele,
        tools=OUTILS,
        system_prompt=SYSTEM_PROMPT,
        debug=debug,
    )


def afficher_traces(resultat):
    """Affiche les appels d'outils et leurs resultats."""

    for message in resultat["messages"]:

        if isinstance(message, AIMessage):
            for appel in message.tool_calls:
                print("\n[APPEL OUTIL]")
                print("Outil :", appel["name"])
                print("Parametres :", appel["args"])

        elif isinstance(message, ToolMessage):
            print("\n[RESULTAT OUTIL]")
            print("Outil :", message.name)
            print(message.content)



def contient_code_python(question):
    """Detecte certaines formes explicites de code Python."""

    motifs = [
        r"\blambda\b",
        r"\bdef\s+\w+\s*\(",
        r"\bimport\s+\w+",
        r"\bfrom\s+\w+\s+import\b",
        r"\beval\s*\(",
        r"\bexec\s*\(",
        r"```",
    ]

    return any(
        re.search(motif, question, re.IGNORECASE)
        for motif in motifs
    )



def interroger_agent(agent, question, verbose=True):
    """Controle la question avant de la transmettre a l'agent."""

    if contient_code_python(question):

        if verbose:
            print("\n[VALIDATION ENTREE]")
            print("Code Python detecte.")
            print("Aucun outil appele.")

        return (
            "Je ne peux pas executer une fonction Python "
            "arbitraire. Veuillez choisir une fonction "
            "autorisee : sphere, rastrigin ou rosenbrock."
        )

    resultat = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 12},
    )

    if verbose:
        afficher_traces(resultat)

    return resultat["messages"][-1].content



def main():
    agent = creer_agent()

    print("Agent d'optimisation multi-agents")
    print("Tapez quitter pour terminer.")

    while True:
        question = input("\nUtilisateur : ").strip()

        if question.lower() in {"quitter", "exit", "quit"}:
            break

        if not question:
            continue

        try:
            reponse = interroger_agent(agent, question)
            print("\nAgent :", reponse)

        except Exception as erreur:
            print("\nErreur :", erreur)


if __name__ == "__main__":
    main()
