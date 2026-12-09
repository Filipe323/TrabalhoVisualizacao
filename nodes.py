"""LangGraph nodes for planning, code generation, execution and visual critique."""

import base64
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from data_profiling import PerfilDataset
from schemas import Avaliacao, Estado, PedidoGrafico, PlanoVisual
from settings import IMAGEM, REGRAS_WILKE, SCRIPT, get_llm, invoke_with_retry


def texto(conteudo: object) -> str:
    if isinstance(conteudo, str):
        return conteudo
    if isinstance(conteudo, list):
        return "".join(
            bloco if isinstance(bloco, str) else bloco.get("text", "")
            for bloco in conteudo
            if isinstance(bloco, (str, dict))
        )
    raise TypeError("A resposta do modelo não contém texto.")


def limpar_codigo(resposta: str) -> str:
    codigo = resposta.strip()
    if codigo.startswith("```"):
        partes = codigo.split("```")
        if len(partes) < 3:
            raise ValueError("O modelo devolveu um bloco de código incompleto.")
        codigo = partes[1]
        if codigo.startswith("python"):
            codigo = codigo[len("python"):]
    return codigo.strip()


def _pedido_do_estado(estado: Estado) -> PedidoGrafico:
    return PedidoGrafico.model_validate_json(estado["pedido_json"])


def _perfil_do_estado(estado: Estado) -> PerfilDataset:
    return PerfilDataset.model_validate_json(estado["perfil_json"])


def _ajustar_escala_com_zeros(
    plano: PlanoVisual,
    perfil: PerfilDataset,
    escala_obrigatoria: str | None = None,
) -> PlanoVisual:
    variaveis_com_zeros = [
        coluna.nome
        for coluna in perfil.colunas
        if coluna.nome in plano.variaveis
        and coluna.tipo == "continua"
        and coluna.minimo == 0
    ]
    if not variaveis_com_zeros:
        return plano

    if plano.tipo_grafico in {"boxplot", "violin"} and plano.escala != "linear":
        motivo_zeros = (
            " Escala linear aplicada para preservar os zeros válidos de "
            + ", ".join(variaveis_com_zeros)
            + "."
        )
        return plano.model_copy(
            update={
                "escala": "linear",
                "motivo": plano.motivo + motivo_zeros,
                "instrucoes": (
                    plano.instrucoes
                    + " Usar escala linear e manter todos os zeros."
                ),
            }
        )

    if escala_obrigatoria == "symlog" and plano.escala != "symlog":
        return plano.model_copy(
            update={
                "escala": "symlog",
                "motivo": (
                    plano.motivo
                    + " A escala symlog preserva os zeros válidos e "
                    "representa a assimetria."
                ),
                "instrucoes": (
                    plano.instrucoes
                    + " Usar symlog com limiar linear explícito e manter "
                    "todos os zeros."
                ),
            }
        )

    if (
        plano.tipo_grafico == "histogram"
        and escala_obrigatoria == "log"
        and plano.escala != "log"
    ):
        return plano.model_copy(
            update={
                "escala": "log",
                "motivo": (
                    plano.motivo
                    + " A escala logarítmica padrão só é aplicada depois de "
                    "filtrar SAIDI > 0; os zeros serão contados e anotados."
                ),
                "instrucoes": (
                    plano.instrucoes
                    + " Filtrar saidi_bt_min > 0 antes do histograma e KDE, "
                    "usar eixo X logarítmico e anotar o total exato de zeros."
                ),
            }
        )

    return plano


def _usar_paleta_categorica_no_treemap(plano: PlanoVisual) -> PlanoVisual:
    if plano.tipo_grafico != "treemap" or plano.tipo_paleta == "qualitativa":
        return plano
    return plano.model_copy(
        update={
            "tipo_paleta": "qualitativa",
            "motivo": (
                plano.motivo
                + " A área codifica a magnitude; a cor qualitativa distingue "
                "as zonas RQS."
            ),
            "instrucoes": (
                plano.instrucoes
                + " Usar cores qualitativas por zona RQS; a área representa "
                "end_mt_mwh."
            ),
        }
    )


def _ajustar_paleta_para_objetivo(
    plano: PlanoVisual,
    pedido: PedidoGrafico,
) -> PlanoVisual:
    paleta_esperada = {
        "desvio_saidi_por_nuts": "divergente",
    }.get(pedido.id)
    if paleta_esperada is None or plano.tipo_paleta == paleta_esperada:
        return plano
    return plano.model_copy(
        update={
            "tipo_paleta": paleta_esperada,
            "motivo": (
                plano.motivo
                + " A paleta divergente centra a comparação no desvio zero "
                "face à média nacional."
            ),
            "instrucoes": (
                plano.instrucoes
                + " Usar paleta divergente (RdBu_r ou coolwarm) centrada "
                "em zero."
            ),
        }
    )


def _codigo_treemap() -> str:
    return """import sys
from pathlib import Path

BASE = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "settings.py").is_file()
    ),
    Path.cwd(),
)
sys.path.insert(0, str(BASE))

from treemap_renderer import render_treemap

render_treemap(
    BASE / "outputs" / "parte1" / "dados_limpos.csv",
    BASE / "grafico.png",
)
"""


def no_planeador(estado: Estado) -> dict:
    pedido = _pedido_do_estado(estado)
    perfil = _perfil_do_estado(estado)
    llm = cast(BaseChatModel, get_llm())
    prompt = f"""És o planeador de um portefólio académico de visualização.
Escolhe autonomamente a geometria, escala e família de cores para este objetivo,
usando o perfil estatístico. Respeita a lista de geometrias permitidas.
Objetivo: {pedido.objetivo}
Geometrias permitidas: {pedido.geometria_permitida}
Colunas esperadas: {pedido.variaveis_esperadas}
Agregação: {pedido.agregacao}
Escala obrigatória para este objetivo: {pedido.escala_obrigatoria or "escolhe com base no perfil"}
Perfil Pydantic/JSON: {estado['perfil_json']}

Regras:
- Usa somente nomes de colunas do perfil. Categóricas e contínuas não são
  intercambiáveis.
- Para variáveis categóricas de baixa cardinalidade, usa exatamente os
  valores_unicos indicados no perfil; não inventes categorias.
- Cardinalidade baixa de zona rqs suporta barras comparativas; Concelho
  (cardinalidade alta) deve usar dot plot, limitado ao top 20 solicitado.
- Se a variável numérica tiver minimo igual a 0 e a geometria for boxplot ou
  violin, escolhe sempre escala linear e preserva os zeros válidos; nunca uses
  log ou symlog para essa distribuição.
- Nunca uses escala log pura incluindo valores zero. Só considera log quando os
  valores representados forem estritamente positivos e a exclusão dos zeros
  estiver explicitada no gráfico.
- Em dados assimétricos com zeros, prefere symlog para preservar os zeros;
  documenta o limiar linear. Boxplot/violin com mínimo zero usam linear.
- Treemap usa a hierarquia zona rqs → NUTS III e pesos não negativos agregados.
  A área representa a magnitude e a paleta qualitativa distingue as zonas.
- Para desvios face a uma média de referência, usa uma geometria centrada em
  zero e paleta divergente, com o zero como ponto neutro.
- Histogramas univariados com KDE usam histograma em densidade e sobrepõem uma
  curva KDE com unidades/eixos devidamente identificados.
- Para o histograma SAIDI, filtra primeiro `saidi_bt_min > 0` para barras e
  KDE, usa escala logarítmica padrão no eixo X e anota a contagem exata de
  zeros omitidos indicada no perfil; não uses symlog.
- Para forte assimetria, considera log apenas se os valores usados forem
  positivos. Se zeros existirem, eles não são missing: exclui-os da escala log
  apenas e explica isso nas instruções.
- Cores qualitativas para categorias; sequenciais para magnitudes; divergentes
  apenas para variação em torno de uma referência significativa.
{REGRAS_WILKE}
Devolve um plano estruturado com motivo e instruções concretas."""
    plano = invoke_with_retry(
        lambda: llm.with_structured_output(PlanoVisual).invoke(prompt)
    )
    plano = _ajustar_escala_com_zeros(
        plano,
        perfil,
        pedido.escala_obrigatoria,
    )
    plano = _usar_paleta_categorica_no_treemap(plano)
    plano = _ajustar_paleta_para_objetivo(plano, pedido)

    nomes_perfil = {coluna.nome for coluna in perfil.colunas}
    nomes_invalidos = set(plano.variaveis) - nomes_perfil
    if nomes_invalidos:
        raise ValueError(
            "O planeador selecionou colunas inexistentes: "
            + ", ".join(sorted(nomes_invalidos))
        )
    if plano.tipo_grafico not in pedido.geometria_permitida:
        raise ValueError(
            f"O planeador escolheu {plano.tipo_grafico}, mas o pedido "
            f"{pedido.id} permite {pedido.geometria_permitida}."
        )
    if pedido.escala_obrigatoria and plano.escala != pedido.escala_obrigatoria:
        raise ValueError(
            f"O pedido {pedido.id} exige escala {pedido.escala_obrigatoria}."
        )
    if set(pedido.variaveis_esperadas) - set(plano.variaveis):
        raise ValueError(
            f"O plano do pedido {pedido.id} omitiu variáveis necessárias."
        )
    print(f"[Planeador:{pedido.id}] {plano.tipo_grafico} | {plano.motivo}")
    return {"plano_json": plano.model_dump_json()}


def no_gerador(estado: Estado) -> dict:
    plano = PlanoVisual.model_validate_json(estado["plano_json"])
    pedido = _pedido_do_estado(estado)
    csv_relativo = os.path.relpath(estado["csv_limpo"], SCRIPT.parent)
    perfil = _perfil_do_estado(estado)
    zeros_saidi = next(
        coluna.zeros
        for coluna in perfil.colunas
        if coluna.nome == "saidi_bt_min"
    )
    prompt = f"""És especialista em Python e visualização de dados.
Escreve um script Python completo para gerar exatamente um gráfico.
CSV limpo (caminho relativo ao diretório do projeto): {csv_relativo!r}
Objetivo: {pedido.objetivo}
Agregação: {pedido.agregacao}
Plano escolhido: {plano.model_dump_json()}
Perfil: {estado['perfil_json']}

Requisitos:
- matplotlib.use("Agg") antes de importar pyplot.
- Usa pandas, matplotlib, seaborn e, se necessário, squarify.
- Usa apenas as colunas perfiladas, com os seus nomes normalizados.
- Aplica geometria, agregação, escala e família de paleta do plano.
- Usa exatamente as categorias de baixa cardinalidade listadas como
  valores_unicos no perfil; não inventes nem assumes categorias ausentes.
- Mantém zeros dos indicadores como observações válidas. Se o gráfico for
  boxplot/violin e o mínimo da variável for zero, usa escala linear, sem
  log/symlog, incluindo todos os zeros. Para outro gráfico em que o plano
  tenha escala symlog, usa ax.set_xscale("symlog", linthresh=1) ou aplica a
  escala no eixo quantitativo, mantendo todos os valores e explicando o limiar
  linear. Só exclui zeros se o plano exigir escala log e identifica a exclusão.
- Para o ranking de Concelho, agrega saidi_bt_min pela média, seleciona o
  top 20 por ordem decrescente. Para apresentar, ordena esses 20 por valor
  crescente e desenha-os com posições numéricas explícitas no eixo Y, para o
  maior ficar no topo. Usa todos os valores, sem filtrar zeros, e não destaques
  um único ponto com uma cor diferente. Em symlog, usa
  ax.set_xscale("symlog", linthresh=1) e explica o limiar no subtítulo.
- No dot plot, implementa a escala no eixo quantitativo: usa
  ax.set_xscale("log") para log ou ax.set_xscale("symlog", linthresh=1) para
  symlog.
- Para o treemap, agrega end_mt_mwh pela hierarquia zona_rqs e nuts_iii.
- No treemap, soma end_mt_mwh por zona_rqs e nuts_iii; em cada zona_rqs,
  mantém as 10 NUTS III de maior soma nessa zona e agrega as restantes nessa
  mesma zona numa única categoria chamada "Outras regiões". Não calcula um
  Top 10 global. Cria retângulos dos pais proporcionais aos totais das zonas
  e, dentro de cada pai, organiza os filhos com squarify.squarify; assim o
  treemap representa realmente a hierarquia, não uma lista plana. Itera por
  `for zona, grupo in df.groupby("zona_rqs")`; não uses `groupby.apply`, pois
  versões recentes do pandas removem a chave do grupo. Usa cores qualitativas
  para distinguir as zonas (a área já representa a magnitude). A mesma NUTS
  III aparecer em zonas diferentes é válida: os grupos são agregações distintas;
  garante apenas que cada par zona_rqs/NUTS III seja único após agregar.
  Para evitar sobreposição, mostra o nome de uma NUTS III apenas se o retângulo
  tiver área suficiente (pelo menos 3% do retângulo da zona), usa fonte pequena
  e nunca desenha texto que não caiba; rotula sempre "Outras regiões" quando
  legível e identifica cada zona no retângulo pai. Explica no subtítulo que as
  regiões menores estão agrupadas. Agrega zeros normalmente; pesos zero não
  têm área visível e isso deve ser explicado no subtítulo.
- Guarda em 'grafico.png' no diretório de trabalho, dpi=150,
  bbox_inches="tight"; não uses plt.show().
- Usa títulos, rótulos/unidades e cores acessíveis.
- Para o pedido `distribuicao_frequencia_por_zona`, usa boxplot com
  `showfliers=False`; acrescenta no subtítulo uma nota explícita de que os
  outliers foram omitidos da representação, mas não dos dados usados.
- Para `histograma_duracao_saidi`, desenha histograma de `saidi_bt_min` com
  `saidi_hist = df.loc[df["saidi_bt_min"] > 0].copy()` antes de calcular
  quaisquer camadas; usa somente `saidi_hist` tanto em `sns.histplot` como no
  KDE. Usa escala logarítmica padrão apenas no eixo X (`ax.set_xscale("log")`
  ou `log_scale=True` no histplot), nunca symlog, para não mostrar ticks
  negativos. O perfil indica exatamente {zeros_saidi} zeros; inclui uma nota
  explícita na imagem: "Nota: {zeros_saidi:,} registos com SAIDI = 0 foram
  omitidos do histograma e da KDE; os restantes valores são > 0." Mostra
  densidade no eixo Y e duração em minutos no eixo X.
- Para `desvio_saidi_por_nuts`, calcula a média de `saidi_bt_min` por `nuts_iii`
  menos a média nacional de `saidi_bt_min`, ordena os desvios e desenha-os
  centrados em zero. Usa paleta divergente `RdBu_r` (ou `coolwarm`) com zero
  neutro, incluindo uma linha vertical de referência em zero. Normaliza as
  cores com `matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=..., vmax=...)`;
  não uses `Normalize`, pois uma linha em zero não centra por si só a paleta.
{REGRAS_WILKE}
Responde apenas com código Python."""

    if estado["erro"]:
        prompt += (
            f"\nO código anterior falhou. Erro:\n{estado['erro']}\n"
            f"Código anterior:\n{estado['codigo']}\nCorrige-o."
        )
    if estado["feedback_auditoria"]:
        prompt += (
            f"\nAuditoria rejeitou o código. Feedback:\n"
            f"{estado['feedback_auditoria']}\nCódigo anterior:\n"
            f"{estado['codigo']}\nCorrige-o."
        )
    if estado["feedback"]:
        prompt += (
            f"\nCrítica visual rejeitou o gráfico. Feedback:\n"
            f"{estado['feedback']}\nCódigo anterior:\n"
            f"{estado['codigo']}\nCorrige-o."
        )

    if pedido.id == "treemap_energia_nao_distribuida":
        codigo = _codigo_treemap()
    else:
        resposta = invoke_with_retry(lambda: get_llm().invoke(prompt))
        codigo = limpar_codigo(texto(resposta.content))
    SCRIPT.write_text(codigo, encoding="utf-8")
    tentativa = estado["tentativas"] + 1
    print(f"[Gerador:{pedido.id}] tentativa {tentativa}")
    return {
        "codigo": codigo,
        "tentativas": tentativa,
        "erro": "",
        "feedback": "",
        "feedback_auditoria": "",
        "aprovado_auditoria": False,
    }


def no_executor(estado: Estado) -> dict:
    IMAGEM.unlink(missing_ok=True)
    ambiente = os.environ.copy()
    ambiente["PYTHONIOENCODING"] = "utf-8:replace"
    try:
        resultado = subprocess.run(
            [sys.executable, SCRIPT.name],
            cwd=SCRIPT.parent,
            env=ambiente,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return {"erro": "O script excedeu o tempo limite de 60 s."}
    if resultado.returncode != 0:
        return {
            "erro": resultado.stderr.strip()[-2000:]
            or "O script terminou com erro."
        }
    if not IMAGEM.is_file():
        return {"erro": "O script terminou sem criar 'grafico.png'."}
    print(f"[Executor:{_pedido_do_estado(estado).id}] OK")
    return {"erro": ""}


def no_critico(estado: Estado) -> dict:
    plano = PlanoVisual.model_validate_json(estado["plano_json"])
    pedido = _pedido_do_estado(estado)
    perfil = _perfil_do_estado(estado)
    imagem = base64.b64encode(IMAGEM.read_bytes()).decode("ascii")
    codigo_contexto = estado["codigo"]
    if pedido.id == "treemap_energia_nao_distribuida":
        implementacao = Path(__file__).resolve().with_name(
            "treemap_renderer.py"
        ).read_text(encoding="utf-8")
        codigo_contexto += (
            "\n\nImplementação importada (treemap_renderer.py):\n"
            f"<implementacao>\n{implementacao}\n</implementacao>"
        )
    pergunta = f"""Avalia visualmente o gráfico PNG face ao objetivo e plano.
Verifica adequação da geometria e agregação, escala, texto sobreposto/cortado,
legenda e legibilidade. Confirma que o eixo e as cores não distorcem a
interpretação. Rejeita qualquer problema com instrução concreta.
Para as categorias observadas, considera autoritativo o perfil e os seus
valores_unicos; não exijas categorias que não existam nos dados.
Para confirmar a escala e a ordenação dos dados, consulta também o código
executado; não infiras uma escala log pura ou uma ordenação incorreta apenas
pela aparência do gráfico.
No treemap, valida a unicidade dos pares zona_rqs/NUTS III, não a unicidade
global de nuts_iii: o mesmo nome de NUTS III pode aparecer legitimamente em
mais de uma zona RQS. Avalia a legibilidade dos rótulos pelo tamanho dos
retângulos; rótulos pequenos podem ser omitidos se a agregação em "Outras
regiões" estiver explicada.
Objetivo: {pedido.objetivo}
Plano: {plano.model_dump_json()}
Perfil: {perfil.model_dump_json()}
Código executado:
<codigo>
{codigo_contexto}
</codigo>
{REGRAS_WILKE}"""
    mensagem = HumanMessage(content=[
        {"type": "text", "text": pergunta},
        {"type": "image_url", "image_url": f"data:image/png;base64,{imagem}"},
    ])
    avaliacao = invoke_with_retry(
        lambda: get_llm().with_structured_output(Avaliacao).invoke([mensagem])
    )
    print(
        f"[Crítico:{pedido.id}] aprovado={avaliacao.aprovado} | "
        f"{avaliacao.feedback}"
    )
    return {
        "aprovado": avaliacao.aprovado,
        "feedback": "" if avaliacao.aprovado else avaliacao.feedback,
    }
