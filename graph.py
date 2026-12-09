"""LangGraph workflow definition and routing."""

from langgraph.graph import END, START, StateGraph

from code_audit import no_auditor_codigo
from nodes import no_critico, no_executor, no_gerador, no_planeador
from schemas import Estado
from settings import MAX_TENTATIVAS


def apos_auditoria(estado: Estado) -> str:
    if estado["aprovado_auditoria"]:
        return "executor"
    return END if estado["tentativas"] >= MAX_TENTATIVAS else "gerador"


def apos_executor(estado: Estado) -> str:
    if estado["erro"]:
        return END if estado["tentativas"] >= MAX_TENTATIVAS else "gerador"
    return "critico"


def apos_critico(estado: Estado) -> str:
    if estado["aprovado"] or estado["tentativas"] >= MAX_TENTATIVAS:
        return END
    return "gerador"


def construir_grafo():
    grafo = StateGraph(Estado)
    grafo.add_node("planeador", no_planeador)
    grafo.add_node("gerador", no_gerador)
    grafo.add_node("auditor_codigo", no_auditor_codigo)
    grafo.add_node("executor", no_executor)
    grafo.add_node("critico", no_critico)
    grafo.add_edge(START, "planeador")
    grafo.add_edge("planeador", "gerador")
    grafo.add_edge("gerador", "auditor_codigo")
    grafo.add_conditional_edges(
        "auditor_codigo", apos_auditoria, ["executor", "gerador", END]
    )
    grafo.add_conditional_edges(
        "executor", apos_executor, ["gerador", "critico", END]
    )
    grafo.add_conditional_edges("critico", apos_critico, ["gerador", END])
    return grafo.compile()
