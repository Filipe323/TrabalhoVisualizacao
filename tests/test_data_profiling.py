import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from data_profiling import ResumoPerfil, perfilar_csv


class DataProfilingTests(unittest.TestCase):
    def test_normalizes_columns_profiles_data_and_fills_nulls(self):
        with tempfile.TemporaryDirectory() as diretorio:
            pasta = Path(diretorio)
            csv = pasta / "dataset.csv"
            csv_limpo = pasta / "limpo.csv"
            pd.DataFrame(
                {
                    " Valor MWh ": [10.0, None, 30.0],
                    "Região": ["Norte", None, "Sul"],
                    "Valor-MWh": [1, 2, 3],
                    "Vazia": [None, None, None],
                }
            ).to_csv(csv, index=False, sep=";")
            cadeia = MagicMock()
            cadeia.invoke.return_value = ResumoPerfil(
                resumo="Dataset de consumo por região."
            )
            llm = MagicMock()
            llm.with_structured_output.return_value = cadeia

            perfil = perfilar_csv(csv, llm, csv_limpo, separador=";")
            dados = pd.read_csv(csv_limpo)

            self.assertEqual(
                [coluna.nome for coluna in perfil.colunas],
                ["valor_mwh", "regiao", "valor_mwh_2"],
            )
            self.assertEqual(perfil.linhas, 3)
            self.assertEqual(perfil.colunas[0].tipo, "continua")
            self.assertEqual(perfil.colunas[0].cardinalidade, 3)
            self.assertEqual(perfil.colunas[0].minimo, 10.0)
            self.assertEqual(perfil.colunas[0].maximo, 30.0)
            self.assertEqual(perfil.colunas[0].assimetria, 0.0)
            self.assertEqual(perfil.colunas[0].nulos_preenchidos, 1)
            self.assertEqual(perfil.colunas[1].tipo, "categorica")
            self.assertEqual(perfil.colunas[1].nulos_preenchidos, 1)
            self.assertEqual(
                perfil.colunas[1].valores_unicos,
                ["Norte", "Sul"],
            )
            self.assertEqual(perfil.colunas[0].zeros, 0)
            self.assertEqual(dados["valor_mwh"].tolist(), [10.0, 20.0, 30.0])
            self.assertTrue(dados["regiao"].notna().all())
            llm.with_structured_output.assert_called_once_with(ResumoPerfil)

    def test_removes_non_zone_rows_and_profiles_exact_zone_categories(self):
        with tempfile.TemporaryDirectory() as diretorio:
            pasta = Path(diretorio)
            csv = pasta / "dataset.csv"
            csv_limpo = pasta / "limpo.csv"
            pd.DataFrame(
                {
                    "zona rqs": ["Zona A", "zona b", "Concelho", "Inválida"],
                    "saifi bt num": [0, 2, 4, 8],
                }
            ).to_csv(csv, index=False, sep=";")
            cadeia = MagicMock()
            cadeia.invoke.return_value = ResumoPerfil(
                resumo="Indicadores por zona."
            )
            llm = MagicMock()
            llm.with_structured_output.return_value = cadeia

            perfil = perfilar_csv(csv, llm, csv_limpo, separador=";")
            dados = pd.read_csv(csv_limpo)

            zonas = next(coluna for coluna in perfil.colunas if coluna.nome == "zona_rqs")
            self.assertEqual(perfil.linhas, 2)
            self.assertEqual(perfil.linhas_zona_rqs_excluidas, 2)
            self.assertEqual(zonas.valores_unicos, ["Zona A", "Zona B"])
            self.assertEqual(dados["zona_rqs"].tolist(), ["Zona A", "Zona B"])

    def test_eredes_schema_preserves_real_zero_observations(self):
        raiz = Path(__file__).resolve().parents[1]
        csv = raiz / "dados_brutos" / (
            "12-continuidade-de-servico-indicadores-gerais-de-continuidade-de-servico.csv"
        )
        if not csv.is_file():
            self.skipTest("O CSV E-REDES local não está disponível.")
        with tempfile.TemporaryDirectory() as diretorio:
            cadeia = MagicMock()
            cadeia.invoke.return_value = ResumoPerfil(
                resumo="Indicadores anuais de continuidade de serviço."
            )
            llm = MagicMock()
            llm.with_structured_output.return_value = cadeia

            perfil = perfilar_csv(csv, llm, Path(diretorio) / "limpo.csv")

        por_nome = {coluna.nome: coluna for coluna in perfil.colunas}
        self.assertEqual(perfil.linhas_originais, 13344)
        self.assertLess(perfil.linhas, perfil.linhas_originais)
        self.assertGreater(perfil.linhas_zona_rqs_excluidas, 0)
        self.assertEqual(por_nome["codigo_concelho"].tipo, "categorica")
        self.assertEqual(por_nome["zona_rqs"].cardinalidade, 3)
        self.assertEqual(
            por_nome["zona_rqs"].valores_unicos,
            ["Zona A", "Zona B", "Zona C"],
        )
        self.assertEqual(por_nome["nuts_iii"].cardinalidade, 24)
        self.assertEqual(por_nome["concelho"].cardinalidade, 278)
        self.assertEqual(por_nome["saidi_bt_min"].tipo, "continua")
        self.assertGreater(por_nome["saidi_bt_min"].zeros, 0)
        self.assertGreater(abs(por_nome["saidi_bt_min"].assimetria or 0), 1)
        self.assertIn("mantidos como valores válidos", perfil.politica_zeros)


if __name__ == "__main__":
    unittest.main()
