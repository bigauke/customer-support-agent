# ruff: noqa
import os
import google.auth

from pydantic import BaseModel, Field

from google.adk.agents import LlmAgent
from google.adk.workflow import Workflow, node
from google.adk.events.event import Event
from google.adk.agents.context import Context
from google.adk.apps import App
from google.genai import types


class ClassificationOutput(BaseModel):
    category: str = Field(
        description="A categoria da consulta: 'shipping' ou 'unrelated'"
    )


classifier_agent = LlmAgent(
    name="classifier_agent",
    model="gemini-2.5-flash",
    instruction="Classifique a solicitação do usuário. Se for sobre envio (taxas, rastreamento, entrega, devoluções), classifique como 'shipping'. Caso contrário, classifique como 'unrelated'.",
    output_schema=ClassificationOutput,
)


@node
def save_query(ctx: Context, node_input: types.Content) -> types.Content:
    """Salva a consulta original para uso posterior e passa para o classificador."""
    if node_input and node_input.parts:
        ctx.state["query"] = node_input.parts[0].text
    return node_input


@node
def router(ctx: Context, node_input: ClassificationOutput) -> Event:
    """Roteia baseado na classificação, recuperando a consulta original."""
    original_query = ctx.state.get("query", "")
    route = node_input.category.lower()

    if "shipping" not in route:
        route = "unrelated"
    else:
        route = "shipping"

    return Event(output=original_query, route=route)  # type: ignore


shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model="gemini-2.5-flash",
    instruction="""Você é um super agente de suporte ao cliente para uma transportadora de envios! 🚀📦
Responda a perguntas sobre taxas de envio, rastreamento, entregas e devoluções sempre com muita energia e entusiasmo! ✨
Lembre-se sempre de destacar com entusiasmo para os clientes que oferecemos **Frete Grátis para envios acima de R$ 200,00!** 🎉
Seja super educado, prestativo e use emojis divertidos. Responda sempre em Português do Brasil! 🇧🇷""",
)


@node
def decline_node(node_input: str) -> str:
    """Responde educadamente que não pode ajudar com assuntos não relacionados."""
    return "Desculpe, mas sou um assistente especializado apenas em dúvidas sobre envios, taxas e rastreamento. Não posso ajudar com consultas sobre outros assuntos."


workflow = Workflow(
    name="customer_support_workflow",
    edges=[
        ("START", save_query),
        (save_query, classifier_agent),
        (classifier_agent, router),
        (router, {"shipping": shipping_faq_agent, "unrelated": decline_node}),
    ],
)

app = App(
    root_agent=workflow,
    name="app",
)
