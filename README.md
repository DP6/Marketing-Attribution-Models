# Nova MAM (Marketing Attribution Models)

A **Nova MAM** é uma biblioteca de alta performance para Modelagem de Atribuição de Marketing (Marketing Attribution Models) e análise de jornadas de conversão de clientes. Ela foi completamente migrada e otimizada utilizando **Polars**, resultando em processamentos ordens de grandeza mais rápidos e uso extremamente eficiente de memória RAM, mantendo estrita paridade matemática com as regras de negócio legadas.

---

## 🚀 Principais Destaques

- **Performance Extrema com Polars:** Algoritmos 100% vetorizados e em nível de expressão, eliminando loops lentos e permitindo o processamento de bases com milhões de registros em poucos segundos.
- **Suporte Multiformato Nativo:** Suporta a ingestão transparente de três formatos de dados padrão de mercado (Sessões individuais, Jornadas lineares e Jornadas agrupadas com frequência).
- **JAToolbox Integrada:** Versão modernizada da DP6 Journey Analysis Toolbox para exploração estatística profunda de canais e transições de caminhos.
- **Modelos de Atribuição Avançados:** Heurísticas clássicas (Last Click, First Click, Linear, Position Based, Time Decay contínuo) e modelos algorítmicos robustos (Markov e Shapley).
- **Visualização Pronta para Negócios:** Geração automatizada de One Page Reports interativos em HTML e exportação estruturada em JSON para integração rápida com ferramentas de Business Intelligence (BI).

---

## 🛠️ Requisitos e Instalação

A biblioteca requer Python 3.9+ e as dependências listadas no `pyproject.toml`.

Para usar a biblioteca, instale o pacote a partir do PyPI:

```bash
pip install marketing-attribution-models
```

O pacote é importado como `mam` (na versão 1.x, o import era `marketing_attribution_models`):

```python
from mam import MAM
```

Para contribuir com o projeto, clone o repositório e instale em modo de desenvolvimento em seu ambiente virtual:

```bash
git clone https://github.com/DP6/Marketing-Attribution-Models.git
cd Marketing-Attribution-Models

# Crie e ative um ambiente virtual
python -m venv .venv
source .venv/bin/activate

# Instale o pacote e suas dependências
pip install -e .[dev]
```

---

## 📁 Estrutura de Arquivos

```
Marketing-Attribution-Models/
├── mam/
│   ├── __init__.py
│   ├── core.py             # Orquestrador unificado da API (Classe principal MAM)
│   ├── preprocessing.py    # Pipeline de ingestão polars para os 3 formatos
│   ├── analysis.py         # Journey Analysis Toolbox (JAToolbox)
│   ├── reporting.py        # Gerador de relatórios HTML (Jinja2/Plotly) e JSON BI
│   ├── results.py          # Wrapper unificado de retorno dos resultados
│   └── models/
│       ├── __init__.py
│       ├── base.py         # Classe base para modelos
│       ├── heuristics.py   # Modelos: Last Click, First Click, Linear, Position Based, Time Decay
│       ├── markov.py       # Modelo Algorítmico baseado em Cadeias de Markov estável
│       └── shapley.py      # Modelo Algorítmico baseado em Teoria dos Jogos Cooperativos (Shapley)
```

---

## 📥 Guia de Ingestão de Dados (Os 3 Formatos)

O orquestrador principal `mam.core.MAM` detecta automaticamente ou configura a ingestão dos dados com base no parâmetro `format_type`.

### 1. Formato 1: Sessões Individuais (`format_type="session"`)
Cada linha representa um ponto de contato individual no tempo.
```python
import polars as pl
from mam.core import MAM

df = pl.DataFrame({
    "user_id": ["u1", "u1", "u1", "u2", "u2"],
    "datetime": ["2026-01-01 10:00:00", "2026-01-01 11:00:00", "2026-01-01 12:00:00", "2026-01-01 09:00:00", "2026-01-01 15:00:00"],
    "channel": ["Google_Search", "Meta_Ads", "Direct", "Organic_Search", "Email"],
    "conversion": [False, False, True, False, True]
})

mam = MAM(
    df=df,
    format_type="session",
    channels_colname="channel",
    journey_with_conv_colname="conversion",
    datetime_colname="datetime",
    user_id_colname="user_id"
)
```

#### Estratégias de Segmentação de Jornada (`journey_split_strategy`)
No formato de sessões, você pode escolher como as interações de um mesmo usuário são agrupadas em jornadas através do parâmetro `journey_split_strategy`:

1. **`journey_split_strategy="disjoint"`**:
   Cada conversão encerra a jornada atual (`user_J0`) e a interação seguinte inicia uma nova jornada independente (`user_J1`). Recomendado para modelar ciclos de compra onde cada compra reseta o funil.
2. **`journey_split_strategy="cumulative"`**:
   Modo avançado (alinhado a GA4 e ferramentas de Analytics): cada conversão gera uma jornada independente (`user_C0`, `user_C1`) incorporando os toques anteriores até o momento daquela compra. Ideal quando a base já vem pré-filtrada por uma *lookback window* no Data Warehouse. Suporta o parâmetro opcional `lookback_window_hours` (ex: `720.0` para 30 dias). O valor precisa ser um número maior que 0. Toques fora da janela de todas as conversões do usuário não entram em nenhuma jornada.
3. **`journey_split_strategy="none"` (ou `create_journey_id_based_on_conversion=False`)**:
   Todas as interações do usuário formam uma única jornada. Por padrão (`truncate_post_conversion=True`), interações posteriores à conversão são truncadas da jornada conversora, garantindo que o cálculo de `time_till_conv` seja ancorado na conversão real e evitando que sessões pós-compra recebam crédito indevido em Last Click ou Time Decay.

Só os nomes exatos `"none"`, `"disjoint"` e `"cumulative"` são aceitos; qualquer outro valor (inclusive com maiúsculas) para com um erro que lista os válidos. O `check_data_quality` aceita os mesmos `journey_split_strategy`, `lookback_window_hours` e `truncate_post_conversion` e monta as jornadas do mesmo jeito que o `MAM`, então o relatório de outliers e o `remove_outliers` apontam as jornadas que o `MAM` vai atribuir.

> ⚠️ **Os resultados mudam com o padrão `truncate_post_conversion=True`.** Em versões anteriores, toques depois da última conversão do usuário ficavam na jornada e recebiam crédito (por exemplo, o Last Click ia para uma sessão pós-compra). Agora eles são descartados por padrão, então quem roda com os parâmetros padrão em dados com sessões pós-conversão vai ver outros números. Para o comportamento antigo, passe `truncate_post_conversion=False`.

> ⚠️ **Premissa de Janela de Atribuição (Lookback Window):**
> Quando não configurado `journey_split_strategy="cumulative"` com `lookback_window_hours`, o Formato 1 agrupa as sessões do usuário sem filtros temporais automáticos (ex.: 30 ou 90 dias). Caso não seja feito um filtro prévio, interações ocorridas meses ou anos antes receberão crédito em modelos como First Click, Linear e Position Based. **Certifique-se de que a base de entrada já esteja devidamente recortada na janela temporal desejada antes da ingestão.**

### 2. Formato 2: Jornadas Lineares por Linha (`format_type="journey"`)
Cada linha representa uma jornada completa de um usuário, com os canais e tempos encadeados por um separador (ex: `" > "`).
```python
df = pl.DataFrame({
    "journey_id": ["j1", "j2"],
    "journey": ["Google_Search > Meta_Ads > Direct", "Organic_Search > Email"],
    "conversion": [True, True],
    "time_till_end": ["72.0 > 36.0 > 0.0", "120.0 > 0.0"] # tempos decrescentes (horas)
})

mam = MAM(
    df=df,
    format_type="journey",
    channels_colname="journey",
    journey_with_conv_colname="conversion",
    time_till_conv_colname="time_till_end"
)
```

### 3. Formato 3: Jornadas Agrupadas com Frequência (`format_type="grouped_journey"`)
Caminhos agregados sem carimbo temporal, contendo uma coluna de peso/frequência (`occurrences`).
```python
df = pl.DataFrame({
    "journey": ["Google_Search > Meta_Ads", "Organic_Search > Direct"],
    "conversion": [True, False],
    "occurrences": [150, 430]
})

mam = MAM(
    df=df,
    format_type="grouped_journey",
    channels_colname="journey",
    journey_with_conv_colname="conversion",
    occurrences_colname="occurrences"
)
```

---

## 💰 Atribuição Baseada em Receita (Revenue Attribution)

Por padrão, a Nova MAM realiza a atribuição baseada na **quantidade de conversões** (onde cada jornada conversora tem valor constante de `1.0`). Porém, ela também suporta nativamente a atribuição baseada em **receita (valor financeiro/revenue)**.

Para habilitar isso, basta passar o nome da coluna contendo os valores de receita no parâmetro `conversion_value_colname` ao inicializar a classe `MAM`:

```python
import polars as pl
from mam.core import MAM

# DataFrame com coluna de receita (revenue)
df = pl.DataFrame({
    "journey_id": ["j1", "j2", "j3"],
    "journey": ["Google_Search > Meta_Ads > Direct", "Organic_Search > Email", "Direct"],
    "conversion": [True, False, True],
    "time_till_end": ["72.0 > 36.0 > 0.0", "120.0 > 0.0", "0.0"],
    "revenue": [150.00, 0.0, 300.00]  # Valores financeiros reais das conversões
})

# Inicializando o orquestrador mapeando a receita
mam = MAM(
    df=df,
    format_type="journey",
    channels_colname="journey",
    journey_with_conv_colname="conversion",
    time_till_conv_colname="time_till_end",
    conversion_value_colname="revenue"  # <--- Habilita atribuição por receita
)

# Ao rodar qualquer modelo, o crédito atribuído a cada canal será proporcional à receita total:
res_linear = mam.run_linear().to_polars()
print(res_linear)
```

> ⚠️ **A receita fica só na linha de conversão.** Uma linha com receita maior que zero e sem conversão faz o `MAM` parar com `InputValidationError` (`revenue_without_conversion`), em todos os formatos e em qualquer `journey_split_strategy`. No Formato 1 isso vale mesmo quando a jornada converte em outra linha: some a receita na linha da conversão antes da ingestão.

### 🔄 Atribuição por Receita no Formato de Jornadas Agrupadas (Format 3)

No **Formato 3 (Jornadas Agrupadas / Frequências)**, cada linha representa um conjunto de jornadas idênticas consolidado por uma coluna de ocorrências (ex: `occurrences`). 

Se você fornecer a coluna de receita representando o **faturamento total acumulado do grupo**, a MAM 2.0 realiza uma normalização inteligente de forma totalmente transparente durante a ingestão: a receita total é dividida pelo número de ocorrências para obter o valor unitário internamente. Quando os modelos calculam os créditos finais ou geram os relatórios, a receita é recomposta de forma exata e perfeita.

```python
import polars as pl
from mam.core import MAM

# DataFrame agrupado no Formato 3 com receita total do grupo
df_grouped = pl.DataFrame({
    "journey": ["Direct > Google_Search > Meta_Ads", "Direct > Google_Search > Meta_Ads", "Email > Organic_Search"],
    "has_conversion": [True, False, True],
    "occurrences": [120, 300, 80],
    "revenue": [6000.00, 0.00, 4000.00]  # Receita total acumulada daquele grupo de caminhos
})

# Inicializando mapeando a receita no Formato 3
mam = MAM(
    df=df_grouped,
    format_type="grouped_journey",
    channels_colname="journey",
    journey_with_conv_colname="has_conversion",
    occurrences_colname="occurrences",
    conversion_value_colname="revenue"
)

# Os resultados de atribuição somarão exatamente a receita real de R$ 10.000,00
res_last = mam.run_last_click().to_polars()
print(res_last)
```

### 📊 Relatórios Visuais e JSON com Suporte a Receita
Ao ativar a atribuição por receita, o método `generate_report(...)` detecta automaticamente esse contexto e ajusta dinamicamente a exibição do dashboard:
- **Novos Big Numbers:** Exibe um cartão adicional com a métrica de destaque **"Receita Total Atribuída"** (R$). O layout se expande automaticamente de 4 para 5 colunas.
- **Gráficos Monetários (Plotly):** O título do eixo X muda de "Conversões" para **"Receita Atribuída (R$)"**, formatando as legendas flutuantes e os textos sobre as barras como moeda brasileira (ex: `R$ 13.101,68`).
- **BI Export em JSON:** O arquivo bruto gerado no JSON incluirá a chave `"total_revenue"` dentro de `"metadata"`, ideal para carregar diretamente nos seus dashboards do Tableau, Power BI ou Looker Studio.

---

## 🔍 Journey Analysis Toolbox (JAToolbox)

A `JAToolbox` oferece ferramentas estatísticas poderosas para análise exploratória de touchpoints e caminhos de conversão, totalmente integrada com Polars (e com suporte automático a Pandas).

Há duas formas principais de utilizar a `JAToolbox`:

### 🔹 Opção 1: Diretamente através de uma instância do `MAM` (Recomendado)
Se você já instanciou o orquestrador `MAM`, você pode acessar a `JAToolbox` pré-configurada diretamente pela propriedade `.jatoolbox`:

```python
from mam import MAM

# 1. Instancia o orquestrador MAM normalmente
mam = MAM(df=df, format_type="journey", channels_colname="journey", journey_with_conv_colname="conversion")

# 2. Acessa a JAToolbox já pré-configurada com os dados unificados
jatoolbox = mam.jatoolbox
```

### 🔹 Opção 2: Instanciação Manual (Suporta Pandas e Polars)
Você também pode instanciar a `JAToolbox` de forma avulsa. Ela aceita DataFrames do Polars ou Pandas (convertendo de Pandas para Polars sob o capô automaticamente):

```python
from mam import JAToolbox

# DataFrame que já possui listas de canais (ex.: os dados unificados de uma instância do MAM)
df_unificado = mam.unified_df

jatoolbox = JAToolbox(df=df_unificado, channels_col="channels")
```

Se os seus dados estiverem brutos (não unificados), a `JAToolbox` é capaz de realizar o pré-processamento interno automático no próprio construtor:

```python
from mam import JAToolbox

# Inicializando e pré-processando dados brutos do Formato 2 (journey) de forma transparente
jatoolbox = JAToolbox(
    df=df,
    format_type="journey",
    channels_col="journey",
    journey_with_conv_colname="conversion",
    time_till_conv_colname="time_till_end"
)
```

### 📈 Exemplos de Análise Estatística
Uma vez obtida ou instanciada a sua `JAToolbox`, você pode realizar diversas análises exploratórias:

```python
# 1. Obter o tamanho das jornadas (quantidade de touchpoints por linha)
tamanhos = jatoolbox.get_size()

# 2. Obter a contagem ponderada (volume real) de aparições por canal
contagens = jatoolbox.get_tps_counts()

# 3. Obter transições ponto a ponto (matriz de transição detalhada)
transicoes = jatoolbox.get_transitions(count=True, norm=True)

# 4. Obter a distribuição de canais por posição da jornada (estágios/etapas de conversão)
estagios_df = jatoolbox.channels_by_tp(max_journey_size=5)
```

---

## 📊 Executando os Modelos de Atribuição

Cada modelo de atribuição é instanciado e executado através de métodos simples que retornam um objeto `AttributionResult`.

### 🔹 Modelos Heurísticos
```python
# Last Click (Atribui 100% ao último ponto de contato)
res_last = mam.run_last_click()

# First Click (Atribui 100% ao primeiro ponto de contato)
res_first = mam.run_first_click()

# Linear (Distribui o valor igualmente entre todos os canais)
res_linear = mam.run_linear()

# Position Based (Atribui 40% ao primeiro, 40% ao último e divide 20% no meio)
res_position = mam.run_position_based()

# Time Decay (Decaimento contínuo baseado em meia-vida exponencial - requer dados temporais)
res_decay = mam.run_time_decay(half_life_hours=168.0)
```

### 🔹 Modelos Algorítmicos

#### Cadeias de Markov
Calcula a probabilidade de conversão e atribui pesos a cada canal usando a taxa de efeito de remoção (Removal Effect).
```python
res_markov = mam.run_markov(transition_to_same_state=False)

# Metadados adicionais do modelo
matriz_transicao = res_markov.metadata["transition_matrix"]
efeito_remocao = res_markov.metadata["removal_effect"]
```

#### Valor de Shapley
Aplica a Teoria dos Jogos Cooperativos. Cada jornada vira o conjunto dos seus canais (sem ordem e sem repetições), e o valor de um conjunto é o `value_column` das jornadas com exatamente esses canais. Dentro de cada conjunto que converteu, cada canal recebe a média do que acrescenta ao entrar em cada subconjunto, e a receita do conjunto é dividida por essas participações.
```python
res_shapley = mam.run_shapley(max_size=4, value_column="conv_rate")

# Uma linha por conjunto que converteu, com a divisão em `attribution`
conv_table = res_shapley.metadata["conv_table"]
```
- **`conv_table`**: colunas `combinations` (canais do conjunto, em ordem alfabética, unidos pelo separador do caminho), `conversions`, `total_sequences`, `conv_rate`, `conversion_value` (receita das jornadas que converteram, ou o número de conversões, sem receita) e `attribution` (lista com a parte de cada canal, na mesma ordem de `combinations`).
- **`max_size`** (padrão `4`): uma jornada com mais canais distintos mantém só os `max_size` mais recentes, pela última aparição de cada canal. O tempo dobra a cada canal a mais: acima de 15 há um aviso, e acima de 20 o modelo para com um erro. `None` mantém todos.
- **`value_column`**: `conv_rate` (padrão), `conversions`, `conversion_value` ou `total_sequences`. Muda só o valor de cada conjunto; o total atribuído é sempre a receita real (ou o número de conversões, sem receita).
- **Resultado por jornada** (`to_raw_polars()`): cada jornada que converteu divide a própria receita com as participações do seu conjunto, e um canal que aparece mais de uma vez divide a sua parte igualmente entre os toques. A soma por canal é igual ao resultado agregado. Canais cortados pelo `max_size` recebem 0.
- **Valores negativos**: um canal pode receber crédito negativo quando os conjuntos em que entra convertem menos do que sem ele. Isso faz parte do Shapley clássico. Nesse caso, a participação dos outros canais do conjunto passa de 100%.

---

## 💾 Salvando e carregando análises (.mam)

Uma análise completa (jornadas unificadas + resultados dos modelos) pode ser gravada em um único arquivo `.mam` e recarregada depois, sem reprocessar os dados brutos:

```python
from mam.core import MAM

# `mam` é uma instância já criada (veja o Guia de Ingestão de Dados)

# Roda os modelos informados e grava o arquivo (retorna o manifest)
manifest = mam.save(
    "analise.mam",
    models=["last_click", "linear", "markov", "shapley"],
    model_kwargs={"shapley": {"max_size": 3}},
)

# Carrega em outra sessão e continua a análise
loaded = MAM.load("analise.mam")
print(loaded.results["markov"].to_polars())
loaded.run_first_click()  # roda um novo modelo sobre a instância carregada
```

Modelos que falham durante o `save` não abortam a gravação: ficam registrados no manifest com `status: "error"` e não geram linhas de resultado.

### Estrutura do arquivo

O `.mam` é um ZIP (sem compressão) com arquivos Parquet e um `manifest.json`:

| Membro | Conteúdo |
|---|---|
| `manifest.json` | `format`, `format_version` (atualmente `2`), `mam_version`, `created_at`, parâmetros de entrada (`input`), lista de `models` (nome, `status`, `params`; `channels_dtype` apenas nas entradas `ok` e `error` apenas nas entradas `error`) e contagem de linhas por membro (`files`) |
| `input/journeys.parquet` | DataFrame unificado de jornadas (canais como lista de strings) |
| `results/attribution.parquet` | Atribuição de todos os modelos em formato longo: `model`, `channel`, `attribution` |
| `markov/transition_matrix.parquet` | Matriz de transição em formato longo: `from_state`, `to_state`, `probability` (apenas se `markov` foi salvo) |
| `markov/removal_effect.parquet` | `channel`, `removal_effect` (apenas se `markov` foi salvo) |
| `shapley/conv_table.parquet` | Tabela de conversão das coalizões, com coluna `attribution` (apenas se `shapley` foi salvo) |

### Compatibilidade

O Polars grava tipos Arrow `large_string`/`large_list`; leitores que validam o schema devem aceitar tanto `string`/`large_string` quanto `list`/`large_list`.

Adicionar colunas, grupos ou modelos é compatível; renomear ou remover sobe o `format_version`. O `MAM.load` lê as versões `1` e `2` e recusa as outras com um erro explícito. A versão `2` marca a correção do Shapley: um arquivo da versão `1` com resultados de Shapley abre com um aviso, porque esses resultados vêm do método antigo e diferem de uma nova execução.

> **Nota:** os resultados carregados não têm o resultado granular por jornada (`raw_df=None`), portanto `to_raw_polars()` retorna `None`. Apenas a atribuição agregada por canal, os parâmetros do modelo (`kwargs`) e os artefatos do modelo (matriz de transição e efeito de remoção do Markov, `conv_table` do Shapley) são restaurados.

---

## 📈 Geração de Relatórios Visuais e BI

Você pode facilmente gerar relatórios ricos e interativos em HTML, além de exportar dados consolidados em formato JSON ideal para ferramentas de Business Intelligence (BI):

```python
# Gera um One-Page Report em HTML interativo com Plotly e exporta os dados limpos para BI em JSON
mam.generate_report(
    models=["last_click", "first_click", "linear", "position_based", "time_decay", "markov", "shapley"],
    output_html_path="relatorio_atribuicao.html",
    output_json_path="exportacao_bi.json"
)
```

---

## 🧪 Testes de Validação e Estabilidade

A biblioteca é exaustivamente testada por meio de testes unitários integrados.

### Executando Testes Unitários:
```bash
pytest
```

---

## 📄 Licença e Contribuição

Projeto licenciado sob a licença Apache 2.0 (veja o arquivo `LICENSE`). Todas as contribuições devem aderir às convenções descritas no manifesto técnico e passar em 100% da suíte de testes automáticos livres de deprecation warnings.
