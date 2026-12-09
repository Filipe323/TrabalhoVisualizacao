# PVD — Parte I: Qualidade de Serviço e Interrupções de Energia

Pipeline sobre o dataset público de continuidade de serviço da E-REDES:
limpeza e profiling estruturado, planeamento por LangChain, ciclo LangGraph
Gerador → Auditor de Código → Executor → Crítico Visual e portefólio de seis
gráficos. O modelo predefinido é Gemini 3.1 Flash Lite.
Fonte: [E-REDES Open Data](https://e-redes.opendatasoft.com/explore/).

## Preparação

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Preenche `GOOGLE_API_KEY` no `.env`. Podes alterar o modelo com `GEMINI_MODEL`;
por omissão usa `gemini-3.1-flash-lite`.

## Executar

O CSV E-REDES usado por omissão é
`dados_brutos/12-continuidade-de-servico-indicadores-gerais-de-continuidade-de-servico.csv`.

```powershell
python main.py
```

Os gráficos finais já existentes são ignorados. Para forçar a regeneração:

```powershell
python main.py --force
```

Também podes passar outro CSV separado por ponto e vírgula:

```powershell
python main.py "dados_brutos\outro-dataset.csv"
```

Cada gráfico tem até três tentativas de geração, auditoria, execução e crítica.
Chamadas Gemini com falhas transitórias de rede são repetidas até três vezes,
com cinco segundos de intervalo. O programa continua os restantes gráficos se
um deles falhar e guarda resultados intermédios em `historico_tentativas/`.

## Portefólio e reprodutibilidade

Os resultados ficam em `outputs/parte1/`:

| Ficheiro | Conteúdo |
|---|---|
| `perfil_dataset.json` | Perfil Pydantic completo, incluindo cardinalidade, valores únicos de categorias pequenas, assimetria, zeros e linhas RQS excluídas |
| `dados_limpos.csv` | CSV limpo e convertido, preservado para reproduzir os gráficos |
| `duracao_por_zona.png` | Média de `saidi bt min` por zona rqs, barras horizontais |
| `ranking_concelhos.png` | Top 20 concelhos por duração média, dot plot e escala symlog para preservar zeros |
| `distribuicao_frequencia_por_zona.png` | Distribuição de `saifi bt num` por zona, boxplot sem outliers desenhados e nota explicativa |
| `treemap_energia_nao_distribuida.png` | `end mt mwh` agregado por zona rqs → NUTS III |
| `desvio_saidi_por_nuts.png` | Desvio médio de SAIDI por NUTS III face à média nacional, com paleta divergente centrada em zero |
| `histograma_duracao_saidi.png` | Histograma/KDE de SAIDI positivo em eixo logarítmico, com nota indicando zeros omitidos |
| `historico_tentativas/` | PNGs e scripts versionados de execuções anteriores |
| `scripts/` | Código Python correspondente a cada imagem aprovada |

Zeros nos indicadores são preservados como observações válidas (ausência de
interrupções registadas); não são imputados como valores nulos. Valores nulos
numéricos são preenchidos pela mediana e categóricos pela moda.
No perfil E-REDES, linhas agregadas/inválidas de `zona_rqs` (incluindo
`Concelho`) são excluídas; apenas categorias no formato `Zona A`, `Zona B`, etc.
são mantidas. No treemap, as 10 NUTS III com maior peso em cada zona são
mantidas e as restantes dessa zona são agregadas em «Outras regiões».

Dependências principais: LangChain, LangGraph, Pydantic, pandas, matplotlib,
seaborn e squarify.

## Estrutura do código

| Ficheiro | Responsabilidade |
|---|---|
| `main.py` | Entrada CLI e seleção do CSV |
| `settings.py` | Configuração Gemini, caminhos e regras visuais partilhadas |
| `schemas.py` | Modelos Pydantic, estado do grafo e especificação dos gráficos |
| `data_profiling.py` | Limpeza do CSV e perfil estatístico estruturado |
| `nodes.py` | Planeador, Gerador, Executor e Crítico Visual |
| `code_audit.py` | Validação AST e auditoria de cor/escala |
| `graph.py` | Construção do LangGraph e regras de encaminhamento |
| `portfolio.py` | Execução dos gráficos e gravação de resultados |
| `treemap_renderer.py` | Renderização determinística do treemap hierárquico |
| `tests/` | Testes de profiling, auditoria, roteamento e especificação |
