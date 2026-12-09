"""Command-line entry point for the E-REDES Part I portfolio."""

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from portfolio import executar_portfolio
from schemas import PEDIDOS_PORTFOLIO
from settings import BASE, CSV_PADRAO


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gera o portefólio de seis gráficos da Parte I."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default=str(CSV_PADRAO),
        help="CSV E-REDES separado por ponto e vírgula.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenera também os gráficos aprovados que já existem.",
    )
    argumentos = parser.parse_args()
    caminho = Path(argumentos.csv)
    if not caminho.is_absolute():
        caminho = BASE / caminho
    try:
        return executar_portfolio(caminho, PEDIDOS_PORTFOLIO, force=argumentos.force)
    except (FileNotFoundError, ValueError) as erro:
        parser.error(str(erro))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
