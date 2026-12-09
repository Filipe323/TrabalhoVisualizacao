import tempfile
import unittest
from pathlib import Path

import pandas as pd

from treemap_renderer import render_treemap


class TreemapRendererTests(unittest.TestCase):
    def test_renders_nested_zone_and_nuts_treemap(self):
        with tempfile.TemporaryDirectory() as diretorio:
            pasta = Path(diretorio)
            csv = pasta / "dados.csv"
            png = pasta / "treemap.png"
            linhas = [
                {
                    "zona_rqs": zona,
                    "nuts_iii": f"Região {indice:02d}",
                    "end_mt_mwh": float(indice + 1),
                }
                for zona in ("Zona A", "Zona B", "Zona C")
                for indice in range(12)
            ]
            pd.DataFrame(linhas).to_csv(csv, index=False)

            render_treemap(csv, png)

            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 1000)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_rejects_negative_energy_weights(self):
        with tempfile.TemporaryDirectory() as diretorio:
            pasta = Path(diretorio)
            csv = pasta / "dados.csv"
            pd.DataFrame(
                {
                    "zona_rqs": ["Zona A"],
                    "nuts_iii": ["Região"],
                    "end_mt_mwh": [-1],
                }
            ).to_csv(csv, index=False)

            with self.assertRaisesRegex(ValueError, "pesos negativos"):
                render_treemap(csv, pasta / "treemap.png")


if __name__ == "__main__":
    unittest.main()
