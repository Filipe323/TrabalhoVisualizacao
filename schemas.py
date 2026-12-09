"""Pydantic models and shared graph state for the portfolio workflow."""

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

TipoGrafico = Literal[
    "bar",
    "dot_plot",
    "diverging_bar",
    "boxplot",
    "violin",
    "histogram",
    "treemap",
]
TipoEscala = Literal["linear", "log", "symlog"]
TipoPaleta = Literal["qualitativa", "sequencial", "divergente"]


class PedidoGrafico(BaseModel):
    id: str
    objetivo: str
    geometria_permitida: list[TipoGrafico]
    variaveis_esperadas: list[str]
    agregacao: str
    limite_categorias: int | None = None
    escala_obrigatoria: TipoEscala | None = None


class PlanoVisual(BaseModel):
    tipo_grafico: TipoGrafico
    variaveis: list[str] = Field(min_length=1)
    escala: TipoEscala
    tipo_paleta: TipoPaleta
    motivo: str
    instrucoes: str


class Avaliacao(BaseModel):
    aprovado: bool
    feedback: str


class Estado(TypedDict):
    csv: str
    csv_limpo: str
    pergunta: str
    pedido_json: str
    perfil_json: str
    plano_json: str
    codigo: str
    erro: str
    feedback: str
    feedback_auditoria: str
    aprovado: bool
    aprovado_auditoria: bool
    tentativas: int


PEDIDOS_PORTFOLIO = (
    PedidoGrafico(
        id="duracao_por_zona",
        objetivo=(
            "Comparar a duração média de falhas em Baixa Tensão "
            "(saidi_bt_min) por zona rqs; produzir barras horizontais "
            "ordenadas, com média calculada sobre os anos e concelhos."
        ),
        geometria_permitida=["bar"],
        variaveis_esperadas=["zona_rqs", "saidi_bt_min"],
        agregacao="média por zona rqs",
    ),
    PedidoGrafico(
        id="ranking_concelhos",
        objetivo=(
            "Rankear os 20 concelhos com maior duração média de falhas em "
            "Baixa Tensão (saidi_bt_min), agregando anos; usar escala symlog "
            "para representar a forte assimetria sem excluir valores zero."
        ),
        geometria_permitida=["dot_plot"],
        variaveis_esperadas=["concelho", "saidi_bt_min"],
        agregacao="média por concelho",
        limite_categorias=20,
        escala_obrigatoria="symlog",
    ),
    PedidoGrafico(
        id="distribuicao_frequencia_por_zona",
        objetivo=(
            "Mostrar a distribuição de saifi_bt_num por zona rqs, incluindo "
            "zeros válidos, usando boxplot sem outliers extremos visíveis "
            "(showfliers=False) e anotando esta decisão no subtítulo."
        ),
        geometria_permitida=["boxplot"],
        variaveis_esperadas=["zona_rqs", "saifi_bt_num"],
        agregacao="distribuição por zona rqs",
    ),
    PedidoGrafico(
        id="treemap_energia_nao_distribuida",
        objetivo=(
            "Mostrar a proporção de end_mt_mwh numa hierarquia zona rqs → "
            "NUTS III; agregar por cada par de categorias, reconhecendo que "
            "a mesma NUTS III pode surgir legitimamente em mais de uma zona, "
            "e usar treemap."
        ),
        geometria_permitida=["treemap"],
        variaveis_esperadas=["zona_rqs", "nuts_iii", "end_mt_mwh"],
        agregacao="soma por zona rqs e NUTS III",
    ),
    PedidoGrafico(
        id="desvio_saidi_por_nuts",
        objetivo=(
            "Mostrar o desvio da duração média de falhas (saidi_bt_min) de "
            "cada NUTS III face à média nacional. Calcular média por NUTS III "
            "menos média nacional e usar zero como ponto neutro, com barra "
            "divergente centrada em zero."
        ),
        geometria_permitida=["diverging_bar"],
        variaveis_esperadas=["nuts_iii", "saidi_bt_min"],
        agregacao="média por NUTS III menos média nacional",
    ),
    PedidoGrafico(
        id="histograma_duracao_saidi",
        objetivo=(
            "Mostrar a distribuição univariada da duração de falhas "
            "(saidi_bt_min) num histograma com curva KDE e eixos de densidade. "
            "Filtrar explicitamente saidi_bt_min > 0 para ambas as camadas, "
            "usar escala logarítmica padrão no eixo X e anotar o número exato "
            "de registos SAIDI=0 omitidos."
        ),
        geometria_permitida=["histogram"],
        variaveis_esperadas=["saidi_bt_min"],
        agregacao="distribuição univariada",
        escala_obrigatoria="log",
    ),
)
