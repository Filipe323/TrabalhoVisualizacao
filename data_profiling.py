"""Cleaning and structured profiling for the E-REDES service dataset."""

import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

import pandas as pd
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from settings import invoke_with_retry


TipoColuna = Literal["categorica", "continua"]

CATEGORICAL_COLUMNS = {
    "ano",
    "nuts_iii",
    "codigo_concelho",
    "concelho",
    "zona_rqs",
}
NUMERIC_COLUMNS = {
    "saifi_at_num",
    "saidi_at_min",
    "maifi_at_num",
    "tiepi_mt_min",
    "end_mt_mwh",
    "saifi_mt_num",
    "saidi_mt_min",
    "maifi_mt_num",
    "saifi_bt_num",
    "saidi_bt_min",
}
MAX_CATEGORICAL_VALUES = 20


class PerfilColuna(BaseModel):
    nome: str
    nome_original: str
    tipo: TipoColuna
    cardinalidade: int = Field(ge=0)
    minimo: float | None = None
    maximo: float | None = None
    assimetria: float | None = None
    zeros: int = Field(default=0, ge=0)
    nulos_preenchidos: int = Field(default=0, ge=0)
    valores_unicos: list[str] = Field(default_factory=list)


class PerfilDataset(BaseModel):
    ficheiro: str
    linhas_originais: int
    linhas: int
    linhas_zona_rqs_excluidas: int = Field(default=0, ge=0)
    colunas: list[PerfilColuna]
    resumo: str
    politica_zeros: str


class ResumoPerfil(BaseModel):
    resumo: str = Field(description="Resumo factual do dataset, em português.")


def _normalizar_nome(nome: object, indice: int) -> str:
    texto = unicodedata.normalize("NFKD", str(nome))
    texto = texto.encode("ascii", "ignore").decode("ascii").strip().lower()
    texto = re.sub(r"[^a-z0-9]+", "_", texto).strip("_")
    if texto == "cdigo_concelho":
        texto = "codigo_concelho"
    return texto or f"coluna_{indice + 1}"


def _limpar_dataframe(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], int, dict[str, int], int]:
    if df.empty or len(df.columns) == 0:
        raise ValueError("O CSV não contém linhas ou colunas para analisar.")

    original_names = [str(name) for name in df.columns]
    nomes: list[str] = []
    ocorrencias: dict[str, int] = {}
    for indice, nome in enumerate(original_names):
        base = _normalizar_nome(nome, indice)
        ocorrencias[base] = ocorrencias.get(base, 0) + 1
        nomes.append(base if ocorrencias[base] == 1 else f"{base}_{ocorrencias[base]}")

    limpo = df.copy()
    limpo.columns = nomes
    limpo = limpo.replace(r"^\s*$", pd.NA, regex=True)
    linhas_originais = len(limpo)
    limpo = limpo.dropna(axis=0, how="all").dropna(axis=1, how="all")
    indices_colunas = [i for i, nome in enumerate(nomes) if nome in limpo.columns]
    original_names = [original_names[i] for i in indices_colunas]

    if limpo.empty or len(limpo.columns) == 0:
        raise ValueError("O CSV não contém dados após remover valores totalmente nulos.")

    linhas_zona_rqs_excluidas = 0
    if "zona_rqs" in limpo.columns:
        zona = limpo["zona_rqs"].astype("string").str.strip()
        letra_zona = zona.str.extract(
            r"(?i)^zona\s+([a-z])$", expand=False
        )
        zonas_validas = letra_zona.notna()
        linhas_zona_rqs_excluidas = int((~zonas_validas).sum())
        limpo = limpo.loc[zonas_validas].copy()
        limpo["zona_rqs"] = "Zona " + letra_zona.loc[zonas_validas].str.upper()
        if limpo.empty:
            raise ValueError(
                "Não existem linhas com zonas RQS válidas (por exemplo, "
                "'Zona A' ou 'Zona B') no CSV."
            )

    for coluna in limpo.columns:
        if coluna not in CATEGORICAL_COLUMNS:
            valores = limpo[coluna].astype("string").str.strip().str.replace(
                ",", ".", regex=False
            )
            numericos = pd.to_numeric(valores, errors="coerce")
            conversoes_invalidas = int(
                (valores.notna() & numericos.isna()).sum()
            )
            if coluna in NUMERIC_COLUMNS or (
                conversoes_invalidas == 0 and numericos.notna().any()
            ):
                limpo[coluna] = numericos

    nulos_preenchidos = {
        coluna: int(limpo[coluna].isna().sum())
        for coluna in limpo.columns
    }
    for coluna in limpo.columns:
        nulos = nulos_preenchidos[coluna]
        if not nulos:
            continue
        serie = limpo[coluna]
        if pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie):
            preenchimento = serie.median()
        else:
            modos = serie.mode(dropna=True)
            preenchimento = modos.iloc[0] if not modos.empty else None
        if pd.isna(preenchimento):
            raise ValueError(
                f"Não foi possível preencher os valores nulos da coluna '{coluna}'."
            )
        limpo[coluna] = serie.fillna(preenchimento)

    return (
        limpo,
        original_names,
        linhas_originais,
        nulos_preenchidos,
        linhas_zona_rqs_excluidas,
    )


def _perfis_colunas(
    df: pd.DataFrame,
    nomes_originais: list[str],
    nulos_preenchidos: dict[str, int],
) -> list[PerfilColuna]:
    perfis = []
    for indice, nome in enumerate(df.columns):
        serie = df[nome]
        tipo_continuo = (
            nome not in CATEGORICAL_COLUMNS
            and pd.api.types.is_numeric_dtype(serie)
            and not pd.api.types.is_bool_dtype(serie)
        )
        if tipo_continuo:
            valores = serie.dropna()
            cardinalidade = int(valores.nunique())
            perfis.append(
                PerfilColuna(
                    nome=nome,
                    nome_original=nomes_originais[indice],
                    tipo="continua",
                    cardinalidade=cardinalidade,
                    minimo=float(valores.min()) if not valores.empty else None,
                    maximo=float(valores.max()) if not valores.empty else None,
                    assimetria=(
                        float(valores.skew())
                        if cardinalidade > 2 and valores.std() != 0
                        else 0.0 if cardinalidade > 1 else None
                    ),
                    zeros=int((valores == 0).sum()),
                    nulos_preenchidos=nulos_preenchidos[nome],
                )
            )
        else:
            valores_unicos = (
                sorted(str(valor) for valor in serie.dropna().unique())
                if serie.nunique(dropna=True) <= MAX_CATEGORICAL_VALUES
                else []
            )
            perfis.append(
                PerfilColuna(
                    nome=nome,
                    nome_original=nomes_originais[indice],
                    tipo="categorica",
                    cardinalidade=int(serie.nunique(dropna=True)),
                    nulos_preenchidos=nulos_preenchidos[nome],
                    valores_unicos=valores_unicos,
                )
            )
    return perfis


def perfilar_csv(
    caminho: Path,
    llm: BaseChatModel,
    csv_limpo: Path,
    separador: str = ";",
) -> PerfilDataset:
    """Read, clean, profile and summarize a semicolon-delimited CSV."""
    df = pd.read_csv(
        caminho,
        sep=separador,
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=True,
    )
    (
        limpo,
        nomes_originais,
        linhas_originais,
        nulos_preenchidos,
        linhas_zona_rqs_excluidas,
    ) = _limpar_dataframe(df)
    perfis = _perfis_colunas(limpo, nomes_originais, nulos_preenchidos)
    csv_limpo.parent.mkdir(parents=True, exist_ok=True)
    limpo.to_csv(csv_limpo, index=False, encoding="utf-8-sig")

    fatos = {
        "linhas": len(limpo),
        "linhas_zona_rqs_excluidas": linhas_zona_rqs_excluidas,
        "colunas": [perfil.model_dump() for perfil in perfis],
        "politica_zeros": (
            "Zeros nos indicadores de interrupção são mantidos como valores "
            "válidos (ausência de interrupções registadas), nunca imputados "
            "como nulos."
        ),
    }
    prompt_resumo = (
        "Resume em uma ou duas frases o dataset usando apenas os metadados. "
        "Não inventes conclusões. Os zeros dos indicadores são observações "
        "válidas, não valores em falta.\n"
        f"Metadados:\n{json.dumps(fatos, ensure_ascii=False)}"
    )
    resultado = invoke_with_retry(
        lambda: llm.with_structured_output(ResumoPerfil).invoke(prompt_resumo)
    )
    return PerfilDataset(
        ficheiro=caminho.name,
        linhas_originais=linhas_originais,
        linhas=len(limpo),
        linhas_zona_rqs_excluidas=linhas_zona_rqs_excluidas,
        colunas=perfis,
        resumo=resultado.resumo,
        politica_zeros=fatos["politica_zeros"],
    )
