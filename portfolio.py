"""Portfolio orchestration and persistence for the six Part I charts."""

import shutil
import re
from pathlib import Path

from data_profiling import PerfilDataset, perfilar_csv
from graph import construir_grafo
from schemas import Estado, PedidoGrafico
from settings import GeminiNetworkError, MAX_TENTATIVAS, OUTPUTS, get_llm


def _nome_disponivel(pasta: Path, nome: str, extensao: str) -> Path:
    pasta.mkdir(parents=True, exist_ok=True)
    destino = pasta / f"{nome}.{extensao}"
    indice = 1
    while destino.exists():
        destino = pasta / f"{nome}_{indice}.{extensao}"
        indice += 1
    return destino


def _arquivar_tentativas(pasta_outputs: Path) -> int:
    historico = pasta_outputs / "historico_tentativas"
    padrao = re.compile(r".+_\d+$")
    movidos = 0
    for origem in pasta_outputs.glob("*.png"):
        if not padrao.fullmatch(origem.stem):
            continue
        destino = _nome_disponivel(historico, origem.stem, origem.suffix.lstrip("."))
        shutil.move(str(origem), destino)
        movidos += 1

    pasta_scripts = pasta_outputs / "scripts"
    if pasta_scripts.is_dir():
        historico_scripts = historico / "scripts"
        for origem in pasta_scripts.glob("*.py"):
            if not padrao.fullmatch(origem.stem):
                continue
            destino = _nome_disponivel(
                historico_scripts,
                origem.stem,
                origem.suffix.lstrip("."),
            )
            shutil.move(str(origem), destino)
            movidos += 1
    return movidos


def _grafico_final(pasta_outputs: Path, identificador: str) -> Path:
    return pasta_outputs / f"{identificador}.png"


def _precisa_gerar(
    pasta_outputs: Path,
    identificador: str,
    force: bool,
) -> bool:
    return force or not _grafico_final(pasta_outputs, identificador).is_file()


def _estado_inicial(
    caminho_csv: Path,
    csv_limpo: Path,
    pergunta: str,
    pedido: PedidoGrafico,
    perfil_json: str,
) -> Estado:
    return {
        "csv": str(caminho_csv),
        "csv_limpo": str(csv_limpo),
        "pergunta": pergunta,
        "pedido_json": pedido.model_dump_json(),
        "perfil_json": perfil_json,
        "plano_json": "",
        "codigo": "",
        "erro": "",
        "feedback": "",
        "feedback_auditoria": "",
        "aprovado": False,
        "aprovado_auditoria": False,
        "tentativas": 0,
    }


def executar_portfolio(
    caminho_csv: Path,
    pedidos: tuple[PedidoGrafico, ...],
    force: bool = False,
) -> int:
    caminho_csv = caminho_csv.resolve()
    if not caminho_csv.is_file():
        raise FileNotFoundError(f"CSV não encontrado: {caminho_csv}")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    movidos = _arquivar_tentativas(OUTPUTS)
    if movidos:
        print(
            f"[Portfolio] {movidos} ficheiro(s) intermédio(s) movidos para "
            f"{OUTPUTS / 'historico_tentativas'}."
        )
    csv_limpo = OUTPUTS / "dados_limpos.csv"
    perfil: PerfilDataset = perfilar_csv(
        caminho_csv,
        get_llm(),
        csv_limpo,
        separador=";",
    )
    perfil_json = perfil.model_dump_json(indent=2)
    (OUTPUTS / "perfil_dataset.json").write_text(perfil_json, encoding="utf-8")
    print(
        f"[Data Profiling] {perfil.linhas} linhas, {len(perfil.colunas)} colunas | "
        f"{perfil.linhas_zona_rqs_excluidas} linhas agregadas/inválidas de "
        f"zona_rqs excluídas | "
        f"{perfil.resumo}\n[Zeros] {perfil.politica_zeros}"
    )

    grafo = construir_grafo()
    falhas: list[tuple[str, int, str]] = []
    for pedido in pedidos:
        png_final = _grafico_final(OUTPUTS, pedido.id)
        if not _precisa_gerar(OUTPUTS, pedido.id, force):
            print(f"[Portfolio] já aprovado, ignorado: {png_final.name}")
            continue

        estado = _estado_inicial(
            caminho_csv,
            csv_limpo,
            pedido.objetivo,
            pedido,
            perfil_json,
        )
        try:
            final = grafo.invoke(estado)
        except GeminiNetworkError as erro:
            falhas.append((pedido.id, 0, str(erro)))
            print(f"[Portfolio] falha de rede em {pedido.id}: {erro}")
            continue
        if not final["aprovado"]:
            tentativas = final["tentativas"]
            motivo = (
                final["erro"]
                or final["feedback_auditoria"]
                or final["feedback"]
                or "O gráfico não foi aprovado."
            )
            falhas.append((pedido.id, tentativas, motivo))
            if tentativas >= MAX_TENTATIVAS:
                print(
                    f"[Portfolio] REPROVADO: {pedido.id} atingiu o limite "
                    f"de {MAX_TENTATIVAS} tentativas."
                )
                print(f"[Portfolio] Motivo final: {motivo}")
            else:
                print(
                    f"[Portfolio] {pedido.id} falhou após "
                    f"{tentativas} tentativa(s): {motivo}"
                )
            continue

        shutil.copy2(Path(__file__).resolve().parent / "grafico.png", png_final)
        pasta_scripts = OUTPUTS / "scripts"
        pasta_scripts.mkdir(parents=True, exist_ok=True)
        script_destino = pasta_scripts / f"{pedido.id}.py"
        shutil.copy2(
            Path(__file__).resolve().parent / "script_grafico.py",
            script_destino,
        )
        print(
            f"[Portfolio] aprovado: "
            f"{png_final.relative_to(Path(__file__).resolve().parent)}"
        )

    if falhas:
        print(f"\nPortefólio parcial: {len(pedidos) - len(falhas)}/{len(pedidos)} gráficos aprovados.")
        for identificador, tentativas, motivo in falhas:
            print(
                f"- {identificador} ({tentativas}/{MAX_TENTATIVAS} "
                f"tentativas): {motivo}"
            )
        return 1
    print(f"\nPortefólio completo guardado em {OUTPUTS}")
    return 0
