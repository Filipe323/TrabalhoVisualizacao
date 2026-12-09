"""Deterministic nested treemap renderer for E-REDES energy data."""

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import squarify


def render_treemap(caminho_csv: Path, caminho_png: Path) -> None:
    dados = pd.read_csv(caminho_csv)
    colunas = {"zona_rqs", "nuts_iii", "end_mt_mwh"}
    if not colunas.issubset(dados.columns):
        raise ValueError(
            "O CSV limpo deve conter zona_rqs, nuts_iii e end_mt_mwh."
        )
    if (dados["end_mt_mwh"] < 0).any():
        raise ValueError("O treemap não pode representar pesos negativos.")

    agregado = (
        dados.groupby(["zona_rqs", "nuts_iii"], as_index=False)["end_mt_mwh"]
        .sum()
    )
    folhas: list[dict[str, object]] = []
    for zona, grupo in agregado.groupby("zona_rqs", sort=True):
        grupo = grupo.sort_values("end_mt_mwh", ascending=False)
        principais = grupo.head(10)
        folhas.extend(
            {
                "zona_rqs": str(zona),
                "nuts_iii": str(linha.nuts_iii),
                "end_mt_mwh": float(linha.end_mt_mwh),
            }
            for linha in principais.itertuples(index=False)
            if linha.end_mt_mwh > 0
        )
        restantes = float(grupo.iloc[10:]["end_mt_mwh"].sum())
        if restantes > 0:
            folhas.append(
                {
                    "zona_rqs": str(zona),
                    "nuts_iii": "Outras regiões",
                    "end_mt_mwh": restantes,
                }
            )

    if not folhas:
        raise ValueError("Não há valores positivos de END MT para o treemap.")

    filhos = pd.DataFrame(folhas)
    totais_zona = filhos.groupby("zona_rqs")["end_mt_mwh"].sum()
    zonas = list(totais_zona.index)
    cores = plt.get_cmap("tab10")
    cor_zona = {
        zona: cores(indice % 10)
        for indice, zona in enumerate(zonas)
    }

    retangulos_pai = squarify.squarify(
        squarify.normalize_sizes(totais_zona.tolist(), 1.0, 1.0),
        0.0,
        0.0,
        1.0,
        1.0,
    )
    figura, eixo = plt.subplots(figsize=(16, 10))
    eixo.set_xlim(0, 1)
    eixo.set_ylim(0, 1)
    eixo.set_aspect("auto")
    eixo.axis("off")

    for zona, pai in zip(zonas, retangulos_pai):
        margem = 0.006
        x = pai["x"] + margem
        y = pai["y"] + margem
        largura = max(pai["dx"] - 2 * margem, 0)
        altura = max(pai["dy"] - 2 * margem, 0)
        if largura == 0 or altura == 0:
            continue

        grupo = filhos[
            (filhos["zona_rqs"] == zona) & (filhos["end_mt_mwh"] > 0)
        ].sort_values("end_mt_mwh", ascending=False)
        tamanhos = squarify.normalize_sizes(
            grupo["end_mt_mwh"].tolist(),
            largura,
            altura,
        )
        retangulos_filho = squarify.squarify(
            tamanhos,
            x,
            y,
            largura,
            altura,
        )
        for (_, folha), retangulo in zip(grupo.iterrows(), retangulos_filho):
            eixo.add_patch(
                Rectangle(
                    (retangulo["x"], retangulo["y"]),
                    retangulo["dx"],
                    retangulo["dy"],
                    facecolor=cor_zona[zona],
                    edgecolor="white",
                    linewidth=1.2,
                )
            )
            area_relativa = retangulo["dx"] * retangulo["dy"]
            if (
                area_relativa >= 0.018
                and retangulo["dx"] >= 0.055
                and retangulo["dy"] >= 0.045
            ):
                etiqueta = textwrap.fill(str(folha["nuts_iii"]), width=13)
                eixo.text(
                    retangulo["x"] + retangulo["dx"] / 2,
                    retangulo["y"] + retangulo["dy"] / 2,
                    etiqueta,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black",
                    bbox={
                        "facecolor": "white",
                        "alpha": 0.72,
                        "edgecolor": "none",
                        "pad": 1.5,
                    },
                    clip_on=True,
                )

        eixo.add_patch(
            Rectangle(
                (pai["x"], pai["y"]),
                pai["dx"],
                pai["dy"],
                fill=False,
                edgecolor="black",
                linewidth=2.2,
            )
        )

    legenda = [
        Rectangle((0, 0), 1, 1, facecolor=cor_zona[zona], label=zona)
        for zona in zonas
    ]
    figura.legend(
        handles=legenda,
        title="Zona RQS",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=len(legenda),
        frameon=False,
    )
    figura.suptitle(
        "Energia não distribuída (END MT) por zona RQS e NUTS III\n"
        "Área proporcional à energia; regiões menores agrupadas em "
        "«Outras regiões»; rótulos omitidos nas caixas pequenas",
        fontsize=13,
        y=0.97,
    )
    figura.subplots_adjust(top=0.87, bottom=0.09)
    figura.savefig(caminho_png, dpi=160, bbox_inches="tight")
    plt.close(figura)
