"""Shared configuration and paths for the Part I portfolio."""

import os
import time
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

BASE = Path(__file__).resolve().parent
SCRIPT = BASE / "script_grafico.py"
IMAGEM = BASE / "grafico.png"
OUTPUTS = BASE / "outputs" / "parte1"
MAX_TENTATIVAS = 3
ATRASO_RETRY_SEGUNDOS = 5
MODELO_PADRAO = "gemini-3.1-flash-lite"
CSV_PADRAO = (
    BASE
    / "dados_brutos"
    / "12-continuidade-de-servico-indicadores-gerais-de-continuidade-de-servico.csv"
)

REGRAS_WILKE = """\
Aplica os princípios de Fundamentals of Data Visualization, de Claus O. Wilke:
- Categorias nominais usam paletas qualitativas; magnitudes contínuas usam
  paletas sequenciais; divergentes só representam desvios de um ponto central.
- Nunca uses escala logarítmica com zeros incluídos no eixo. Em distribuições
  boxplot/violin com mínimo zero, usa escala linear e preserva os zeros;
  noutros gráficos assimétricos com zeros, prefere symlog para preservar todos
  os valores; só usa log após excluir zeros da representação e documentar essa
  exclusão.
- Barras quantitativas não logarítmicas começam em zero e são ordenadas quando
  comparam categorias.
- Usa rótulos claros, unidades, cores acessíveis e composição legível.
"""

T = TypeVar("T")


class GeminiNetworkError(ConnectionError):
    """Raised when a transient Gemini/network failure survives all retries."""


def _erro_rede_transitorio(erro: Exception) -> bool:
    vistos: set[int] = set()
    atual: BaseException | None = erro
    while atual is not None and id(atual) not in vistos:
        vistos.add(id(atual))
        nome = type(atual).__name__.lower()
        modulo = type(atual).__module__.lower()
        mensagem = str(atual).lower()
        codigo = getattr(atual, "code", None)
        if codigo in {429, 500, 502, 503, 504}:
            return True
        if isinstance(atual, (ConnectionError, TimeoutError)):
            return True
        if (
            getattr(atual, "errno", None) in {10053, 10054, 10060}
            or getattr(atual, "winerror", None) in {10053, 10054, 10060}
        ):
            return True
        if nome in {
            "connecterror",
            "connecttimeout",
            "readerror",
            "readtimeout",
            "remoteprotocolerror",
            "writeerror",
            "writetimeout",
        }:
            return True
        if "temporarily unavailable" in mensagem or any(
            marcador in mensagem
            for marcador in (
                "winerror 10053",
                "winerror 10054",
                "winerror 10060",
                "connection reset",
                "connection aborted",
                "timed out",
            )
        ):
            return True
        if "google.api_core.exceptions" in modulo and any(
            marcador in nome
            for marcador in ("serviceunavailable", "resourceexhausted", "deadline")
        ):
            return True
        atual = atual.__cause__ or atual.__context__
    return False


def invoke_with_retry(
    chamada: Callable[[], T],
    tentativas: int = MAX_TENTATIVAS,
    pausa: float = ATRASO_RETRY_SEGUNDOS,
) -> T:
    """Invoke an LLM call, retrying transient network errors with a fixed delay."""
    for tentativa in range(1, tentativas + 1):
        try:
            return chamada()
        except Exception as erro:
            if not _erro_rede_transitorio(erro):
                raise
            if tentativa == tentativas:
                raise GeminiNetworkError(
                    f"Gemini indisponível após {tentativas} tentativas: {erro}"
                ) from erro
            print(
                f"[Gemini] Falha de rede transitória na tentativa "
                f"{tentativa}/{tentativas}: {erro}. Nova tentativa em {pausa:g}s."
            )
            time.sleep(pausa)
    raise RuntimeError("A chamada ao Gemini terminou sem resultado.")


def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", MODELO_PADRAO),
        temperature=0,
    )
