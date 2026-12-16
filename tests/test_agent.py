
import json

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, ToolMessage

from agent_optimisation import (
    creer_agent,
    contient_code_python,
    interroger_agent,
)

class FauxModele(FakeMessagesListChatModel):
    """Faux modele capable d'accepter les outils LangChain."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_appel_outil():
    modele = FauxModele(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "optimiser",
                        "args": {
                            "algo": "PSO",
                            "fonction": "sphere",
                            "dim": 2,
                            "budget": 500,
                            "seed": 0,
                        },
                        "id": "appel_test_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="[SCRIPTÉ] Optimisation terminee."
            ),
        ]
    )

    agent = creer_agent(modele=modele)

    resultat = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    "Optimise Sphere en dimension 2 "
                    "avec PSO, budget 500 et seed 0."
                ),
            }
        ]
    })

    messages_outils = [
        message
        for message in resultat["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(messages_outils) == 1

    message_outil = messages_outils[0]

    assert message_outil.name == "optimiser"
    assert message_outil.tool_call_id == "appel_test_1"

    donnees = json.loads(message_outil.content)

    assert "erreur" not in donnees
    assert donnees["algo"] == "PSO"
    assert donnees["fonction"] == "sphere"
    assert donnees["budget"] == 500
    assert donnees["meilleure_valeur"] >= 0

    assert "[SCRIPTÉ]" in resultat["messages"][-1].content

    print("\n[TEST AVEC FAUX MODELE]")
    print("Resultat reel de l'outil :", donnees)
    print("Reponse scriptee :", resultat["messages"][-1].content)


def test_detection_code_python():
    assert contient_code_python(
        "Optimise lambda x: sum(x**2)"
    )

    assert contient_code_python(
        "Execute eval('2+2')"
    )

    assert contient_code_python(
        "def fonction(x): return x**2"
    )


def test_question_autorisee():
    assert not contient_code_python(
        "Optimise Sphere avec PSO en dimension 2"
    )


def test_refus_code_python():

    class AgentInterdit:
        def invoke(self, *args, **kwargs):
            raise AssertionError(
                "Le LLM ne doit pas etre appele"
            )

    reponse = interroger_agent(
        AgentInterdit(),
        "Optimise lambda x: sum(x**2) avec PSO",
        verbose=False
    )

    assert "Je ne peux pas executer" in reponse
    assert "sphere" in reponse
