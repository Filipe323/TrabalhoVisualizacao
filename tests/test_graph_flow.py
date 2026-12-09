import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.graph import END

from code_audit import validar_sintaxe_e_escala
from data_profiling import PerfilColuna, PerfilDataset
from graph import apos_auditoria
from nodes import (
    _ajustar_escala_com_zeros,
    _ajustar_paleta_para_objetivo,
    _usar_paleta_categorica_no_treemap,
)
from portfolio import (
    _arquivar_tentativas,
    _nome_disponivel,
    _precisa_gerar,
)
from schemas import PEDIDOS_PORTFOLIO, PlanoVisual
from settings import GeminiNetworkError, invoke_with_retry


class GraphFlowTests(unittest.TestCase):
    def test_code_audit_must_approve_before_execution(self):
        self.assertEqual(
            apos_auditoria({"aprovado_auditoria": True, "tentativas": 1}),
            "executor",
        )
        self.assertEqual(
            apos_auditoria({"aprovado_auditoria": False, "tentativas": 1}),
            "gerador",
        )
        self.assertEqual(
            apos_auditoria({"aprovado_auditoria": False, "tentativas": 3}),
            END,
        )

    def test_portfolio_requests_cover_required_geometries(self):
        requests = {request.id: request for request in PEDIDOS_PORTFOLIO}
        self.assertEqual(len(requests), 6)
        self.assertEqual(requests["duracao_por_zona"].geometria_permitida, ["bar"])
        self.assertEqual(
            requests["ranking_concelhos"].geometria_permitida, ["dot_plot"]
        )
        self.assertEqual(
            requests["ranking_concelhos"].escala_obrigatoria, "symlog"
        )
        self.assertEqual(
            requests["distribuicao_frequencia_por_zona"].geometria_permitida,
            ["boxplot"],
        )
        self.assertEqual(
            requests["treemap_energia_nao_distribuida"].geometria_permitida,
            ["treemap"],
        )
        self.assertEqual(
            requests["desvio_saidi_por_nuts"].geometria_permitida,
            ["diverging_bar"],
        )
        self.assertEqual(
            requests["histograma_duracao_saidi"].geometria_permitida,
            ["histogram"],
        )
        self.assertEqual(
            requests["histograma_duracao_saidi"].escala_obrigatoria,
            "log",
        )
        self.assertEqual(
            requests["distribuicao_frequencia_por_zona"].geometria_permitida,
            ["boxplot"],
        )

    def test_auditor_rejects_mismatched_scale_and_show(self):
        plano_linear = PlanoVisual(
            tipo_grafico="bar",
            variaveis=["zona_rqs", "saidi_bt_min"],
            escala="linear",
            tipo_paleta="qualitativa",
            motivo="Teste",
            instrucoes="Teste",
        )
        with self.assertRaisesRegex(ValueError, "exige escala linear"):
            validar_sintaxe_e_escala(
                "import matplotlib.pyplot as plt\n"
                "ax.set_xscale('log')\n"
                "plt.savefig('grafico.png')",
                plano_linear,
            )
        with self.assertRaisesRegex(ValueError, "não pode chamar show"):
            validar_sintaxe_e_escala(
                "plt.show()\nplt.savefig('grafico.png')",
                plano_linear,
            )

    def test_zero_heavy_distribution_is_forced_to_linear_scale(self):
        perfil = PerfilDataset(
            ficheiro="dados.csv",
            linhas_originais=3,
            linhas=3,
            colunas=[
                PerfilColuna(
                    nome="saifi_bt_num",
                    nome_original="saifi bt num",
                    tipo="continua",
                    cardinalidade=3,
                    minimo=0,
                    maximo=2,
                    assimetria=1.0,
                )
            ],
            resumo="Indicadores por zona.",
            politica_zeros="Zeros válidos.",
        )
        plano = PlanoVisual(
            tipo_grafico="violin",
            variaveis=["zona_rqs", "saifi_bt_num"],
            escala="log",
            tipo_paleta="qualitativa",
            motivo="Os dados são assimétricos.",
            instrucoes="Mostrar a distribuição.",
        )

        plano_corrigido = _ajustar_escala_com_zeros(plano, perfil)

        self.assertEqual(plano_corrigido.escala, "linear")
        self.assertIn("zeros válidos", plano_corrigido.motivo)
        with self.assertRaisesRegex(ValueError, "exige escala linear"):
            validar_sintaxe_e_escala(
                "ax.set_yscale('log')\nplt.savefig('grafico.png')",
                plano_corrigido,
                perfil,
            )

    def test_symlog_audit_preserves_zero_values(self):
        plano_log = PlanoVisual(
            tipo_grafico="dot_plot",
            variaveis=["concelho", "saidi_bt_min"],
            escala="log",
            tipo_paleta="sequencial",
            motivo="Assimetria com valores zero.",
            instrucoes="Manter os zeros.",
        )
        perfil = PerfilDataset(
            ficheiro="dados.csv",
            linhas_originais=3,
            linhas=3,
            colunas=[
                PerfilColuna(
                    nome="saidi_bt_min",
                    nome_original="saidi bt min",
                    tipo="continua",
                    cardinalidade=3,
                    minimo=0,
                    maximo=2,
                )
            ],
            resumo="Indicadores por concelho.",
            politica_zeros="Zeros válidos.",
        )
        plano = _ajustar_escala_com_zeros(plano_log, perfil, "symlog")

        self.assertEqual(plano.escala, "symlog")
        validar_sintaxe_e_escala(
            "ax.set_xscale('symlog', linthresh=1)\n"
            "plt.savefig('grafico.png')",
            plano,
            perfil,
        )

    def test_saidi_histogram_uses_log_after_zero_filter_is_required(self):
        perfil = PerfilDataset(
            ficheiro="dados.csv",
            linhas_originais=3,
            linhas=3,
            colunas=[
                PerfilColuna(
                    nome="saidi_bt_min",
                    nome_original="saidi bt min",
                    tipo="continua",
                    cardinalidade=3,
                    minimo=0,
                    maximo=2,
                    zeros=1,
                )
            ],
            resumo="Duração de interrupções.",
            politica_zeros="Zeros válidos.",
        )
        plano = PlanoVisual(
            tipo_grafico="histogram",
            variaveis=["saidi_bt_min"],
            escala="linear",
            tipo_paleta="sequencial",
            motivo="Distribuição.",
            instrucoes="Histograma e KDE.",
        )

        plano_corrigido = _ajustar_escala_com_zeros(plano, perfil, "log")

        self.assertEqual(plano_corrigido.escala, "log")
        self.assertIn("Filtrar saidi_bt_min > 0", plano_corrigido.instrucoes)

    def test_treemap_plan_uses_qualitative_palette_for_zone_groups(self):
        plano = PlanoVisual(
            tipo_grafico="treemap",
            variaveis=["zona_rqs", "nuts_iii", "end_mt_mwh"],
            escala="linear",
            tipo_paleta="sequencial",
            motivo="Área por magnitude.",
            instrucoes="Hierarquia.",
        )

        plano_corrigido = _usar_paleta_categorica_no_treemap(plano)

        self.assertEqual(plano_corrigido.tipo_paleta, "qualitativa")
        self.assertEqual(plano.tipo_paleta, "sequencial")

    def test_nuts_deviation_request_uses_divergent_palette(self):
        pedido = next(
            pedido
            for pedido in PEDIDOS_PORTFOLIO
            if pedido.id == "desvio_saidi_por_nuts"
        )
        plano = PlanoVisual(
            tipo_grafico="diverging_bar",
            variaveis=["nuts_iii", "saidi_bt_min"],
            escala="linear",
            tipo_paleta="sequencial",
            motivo="Comparação de magnitudes.",
            instrucoes="Centrar no zero.",
        )

        plano_corrigido = _ajustar_paleta_para_objetivo(plano, pedido)

        self.assertEqual(plano_corrigido.tipo_paleta, "divergente")
        self.assertEqual(plano.tipo_paleta, "sequencial")

    def test_diverging_chart_requires_zero_centered_color_normalization(self):
        plano = PlanoVisual(
            tipo_grafico="diverging_bar",
            variaveis=["nuts_iii", "saidi_bt_min"],
            escala="linear",
            tipo_paleta="divergente",
            motivo="Desvio face à média nacional.",
            instrucoes="Zero neutro.",
        )
        codigo_centrado = (
            "from matplotlib.colors import TwoSlopeNorm\n"
            "norm = TwoSlopeNorm(vcenter=0, vmin=-1, vmax=2)\n"
            "ax.axvline(0)\n"
            "plt.savefig('grafico.png')"
        )
        codigo_normal = (
            "norm = plt.Normalize(-1, 2)\n"
            "ax.axvline(0)\n"
            "plt.savefig('grafico.png')"
        )

        validar_sintaxe_e_escala(codigo_centrado, plano)
        with self.assertRaisesRegex(ValueError, "TwoSlopeNorm"):
            validar_sintaxe_e_escala(codigo_normal, plano)

    def test_log_histogram_requires_positive_saidi_filter(self):
        plano = PlanoVisual(
            tipo_grafico="histogram",
            variaveis=["saidi_bt_min"],
            escala="log",
            tipo_paleta="sequencial",
            motivo="Distribuição positiva.",
            instrucoes="Zeros anotados.",
        )
        codigo_filtrado = (
            "saidi_hist = df.loc[df['saidi_bt_min'] > 0].copy()\n"
            "sns.histplot(data=saidi_hist, x='saidi_bt_min', log_scale=True, "
            "stat='density', kde=True)\n"
            "plt.savefig('grafico.png')"
        )
        codigo_sem_filtro = (
            "sns.histplot(data=df, x='saidi_bt_min', log_scale=True, "
            "stat='density', kde=True)\n"
            "plt.savefig('grafico.png')"
        )

        validar_sintaxe_e_escala(codigo_filtrado, plano)
        with self.assertRaisesRegex(ValueError, "filtrar"):
            validar_sintaxe_e_escala(codigo_sem_filtro, plano)

    def test_treemap_audit_rejects_groupby_apply(self):
        plano = PlanoVisual(
            tipo_grafico="treemap",
            variaveis=["zona_rqs", "nuts_iii", "end_mt_mwh"],
            escala="linear",
            tipo_paleta="qualitativa",
            motivo="Hierarquia.",
            instrucoes="Top 10 por zona.",
        )

        with self.assertRaisesRegex(ValueError, "Não uses groupby.apply"):
            validar_sintaxe_e_escala(
                "df.groupby('zona_rqs').apply(processar)\n"
                "plt.savefig('grafico.png')",
                plano,
            )

    def test_output_names_are_unique(self):
        with tempfile.TemporaryDirectory() as diretorio:
            pasta = Path(diretorio) / "outputs"
            primeira = _nome_disponivel(pasta, "grafico", "png")
            primeira.write_bytes(b"png")
            segunda = _nome_disponivel(pasta, "grafico", "png")
            self.assertNotEqual(primeira, segunda)
            self.assertEqual(primeira.read_bytes(), b"png")

    def test_existing_final_is_skipped_unless_force_is_enabled(self):
        with tempfile.TemporaryDirectory() as diretorio:
            pasta = Path(diretorio)
            (pasta / "ranking_concelhos.png").write_bytes(b"png")

            self.assertFalse(
                _precisa_gerar(pasta, "ranking_concelhos", force=False)
            )
            self.assertTrue(
                _precisa_gerar(pasta, "ranking_concelhos", force=True)
            )
            self.assertTrue(
                _precisa_gerar(pasta, "treemap_energia", force=False)
            )

    def test_numbered_outputs_are_archived_without_moving_final(self):
        with tempfile.TemporaryDirectory() as diretorio:
            pasta = Path(diretorio)
            scripts = pasta / "scripts"
            scripts.mkdir()
            final = pasta / "duracao_por_zona.png"
            tentativa = pasta / "duracao_por_zona_1.png"
            script_tentativa = scripts / "duracao_por_zona_1.py"
            final.write_bytes(b"final")
            tentativa.write_bytes(b"attempt")
            script_tentativa.write_text("pass", encoding="utf-8")

            movidos = _arquivar_tentativas(pasta)

            self.assertEqual(movidos, 2)
            self.assertEqual(final.read_bytes(), b"final")
            self.assertFalse(tentativa.exists())
            self.assertFalse(script_tentativa.exists())
            self.assertTrue(
                (pasta / "historico_tentativas" / tentativa.name).is_file()
            )
            self.assertTrue(
                (
                    pasta
                    / "historico_tentativas"
                    / "scripts"
                    / script_tentativa.name
                ).is_file()
            )

    def test_gemini_retry_waits_between_transient_failures(self):
        chamadas = 0

        def chamada():
            nonlocal chamadas
            chamadas += 1
            if chamadas < 3:
                raise OSError(10053, "connection aborted")
            return "ok"

        with patch("settings.time.sleep") as pausa:
            resultado = invoke_with_retry(chamada, tentativas=3, pausa=5)

        self.assertEqual(resultado, "ok")
        self.assertEqual(chamadas, 3)
        self.assertEqual(pausa.call_count, 2)
        pausa.assert_called_with(5)

    def test_gemini_retry_does_not_retry_permanent_errors(self):
        chamadas = 0

        def chamada():
            nonlocal chamadas
            chamadas += 1
            raise ValueError("invalid request")

        with patch("settings.time.sleep") as pausa:
            with self.assertRaisesRegex(ValueError, "invalid request"):
                invoke_with_retry(chamada, tentativas=3, pausa=5)

        self.assertEqual(chamadas, 1)
        pausa.assert_not_called()

    def test_gemini_retry_raises_clear_error_after_three_failures(self):
        chamadas = 0

        def chamada():
            nonlocal chamadas
            chamadas += 1
            raise OSError(10053, "connection aborted")

        with patch("settings.time.sleep") as pausa:
            with self.assertRaisesRegex(GeminiNetworkError, "após 3 tentativas"):
                invoke_with_retry(chamada, tentativas=3, pausa=5)

        self.assertEqual(chamadas, 3)
        self.assertEqual(pausa.call_count, 2)


if __name__ == "__main__":
    unittest.main()
