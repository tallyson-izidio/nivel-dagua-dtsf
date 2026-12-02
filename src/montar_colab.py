"""Monta o notebook Colab autocontido (notebooks/trabalho_final_colab.ipynb) a partir dos módulos em src/.
Uso: python src/montar_colab.py"""
import re
import nbformat as nbf

C = []


def md(t):
    C.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    C.append(nbf.v4.new_code_cell(t.strip("\n")))


dtsf = open("src/dtsf.py", encoding="utf-8").read()
execu = open("src/executar.py", encoding="utf-8").read()
figs = open("src/figuras.py", encoding="utf-8").read()
carac = open("src/caracterizacao.py", encoding="utf-8").read()

# ============================================================================
md("""
# Previsão do nível d'água de rios do RS de 1 a 24 horas à frente
### Trabalho Final – Tópicos Especiais ESSC: IA Aplicada a Séries Temporais (PPgCC UERN/UFERSA)

Este notebook reproduz **todo** o trabalho: leitura dos dados, caracterização das séries, protocolo contra vazamento de informação do futuro, estudo de ablação do pré-processamento, treino dos 10 modelos e todas as tabelas e figuras do artigo.

**Como usar no Google Colab:** `Ambiente de execução → Executar tudo`. O notebook baixa os dados do repositório (ou pede o upload), instala o que falta e roda tudo. Em CPU, o treino completo leva cerca de 1h30. As sementes são fixas, então os números saem iguais aos do artigo.

| Item pedido no trabalho | Onde está |
|---|---|
| Formulação do problema e fundamentação temporal | Seção 1 |
| Dados, resolução, tamanho do histórico, variáveis exógenas | Seções 1 e 3 |
| Caracterização estatística da série | Seção 4 |
| Protocolo anti-vazamento (com verificações automáticas) | Seções 2.2 e 5 |
| Pré-processamento e estudo de ablação (STL e wavelet) | Seções 2.3, 6 e 8.2 |
| Árvore, XGBoost, CNN-1D, WaveNet, SimpleRNN, LSTM, GRU, CNN-GRU | Seção 2.6 e 7 |
| Bônus: DLinear e PatchTST | Seção 2.6 e 8.5 |
| Baselines ingênuas, MAE, RMSE, MASE, DTW | Seções 2.4, 2.5 e 8.1 |
| Curvas de aprendizado e erro ao longo do horizonte | Seções 8.3 e 8.4 |
""")

md("""
## 0. Preparação do ambiente
""")
code("""
# Instala só o que o Colab não traz por padrão (os demais pacotes já vêm instalados).
import importlib, subprocess, sys
for pacote, modulo in [("PyWavelets", "pywt"), ("xgboost", "xgboost"), ("statsmodels", "statsmodels")]:
    if importlib.util.find_spec(modulo) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pacote], check=True)

import os, json, time, random, warnings
warnings.filterwarnings("ignore")

# ---- Parâmetros de execução -------------------------------------------------
RECALCULAR = True          # True: treina todos os modelos do zero. False: usa resultados/ já existentes.
REFAZER_BUSCA = False      # True: refaz a busca em grade de hiperparâmetros (+~1 h).
THREADS = 1                # 1 núcleo garante números idênticos aos do artigo.
REPO_URL = "https://github.com/tallyson-izidio/nivel-dagua-dtsf"
SERIES, INFO = "dados/series_nivel_horario.csv", "dados/estacoes_info.csv"
ALVOS = ["86125500", "74100000", "72810000"]   # o primeiro é a estação principal
""")
code("""
# Obtém os dados: (1) já presentes, (2) clonando o repositório ou (3) por upload manual.
if not os.path.exists(SERIES):
    if "USUARIO" not in REPO_URL:
        subprocess.run(["git", "clone", "-q", REPO_URL, "repo"], check=True)
        os.chdir("repo")
    else:
        from google.colab import files   # só no Colab
        os.makedirs("dados", exist_ok=True)
        print("Envie series_nivel_horario.csv e estacoes_info.csv")
        for nome, conteudo in files.upload().items():
            open(os.path.join("dados", nome), "wb").write(conteudo)
os.makedirs("resultados", exist_ok=True); os.makedirs("figuras", exist_ok=True)
print("dados:", os.listdir("dados"))
""")

# ============================================================================
md("""
## 1. O problema e por que ele é temporal

**O que prevemos.** O nível d'água (em cm) de uma estação fluviométrica nas **próximas 24 horas**, hora a hora. É um problema de **regressão** (o alvo é um número), de **curto prazo** e com **vários passos à frente** (H = 24). O modelo devolve as 24 horas de uma vez (previsão direta).

**Por que o tempo importa.** O nível de um rio é o resultado de um processo físico que anda num só sentido: a chuva cai, escoa, chega ao rio e a onda de cheia desce de montante para jusante. O que acontece na estação daqui a algumas horas depende do que já aconteceu antes rio acima e da chuva que já caiu. Isso dá três propriedades importantes:
* **seta do tempo**: o passado explica o futuro, nunca o contrário;
* **causalidade estrita**: para prever a hora t+h só podemos usar o que foi medido até a hora t;
* **auto-organização**: a série tem memória longa (subidas rápidas e descidas lentas), e o nível de uma hora é muito parecido com o da hora anterior.

**Os dados.** Base pública do IPH/UFRGS sobre as cheias de 2023 e 2024 no Rio Grande do Sul (Zenodo, DOI 10.5281/zenodo.16929471). Resolução **horária**, de 01/07/2022 a 30/09/2024 (**19.752 horas**, cerca de 27 meses).

**Variáveis.** A série é **multivariada**. Para cada estação-alvo usamos o nível dela, o nível de até 5 estações vizinhas e a chuva de até 3 pluviômetros da mesma bacia. As vizinhas e a chuva são **variáveis exógenas**, mas só conhecidas até o momento da previsão. **Não há covariáveis conhecidas com antecedência** (não usamos previsão do tempo), o que mantém a causalidade estrita.

**Estações-alvo.** As três de maior completude em sub-bacias diferentes: 86125500 (rio da Prata, barragem de PCH), 74100000 (rio Uruguai, Iraí) e 72810000 (rio do Peixe, Tangará).
""")

# ============================================================================
partes = re.split(r"\n# -{20,}\n# (.+?)\n# -{20,}\n", dtsf)
md("""
## 2. Código do pipeline
O código abaixo é o mesmo do módulo `src/dtsf.py` do repositório, dividido em partes comentadas.
""")
code(partes[0])
textos = {
    "Configuração": ("2.1 Configuração e sementes",
                     "Janela de entrada de 72 h, horizonte de 24 h e datas de corte. Divisão: **treino** até 31/12/2023, **validação** de 01/01 a 31/03/2024 e **teste** de 01/04 a 30/09/2024 (cerca de 67/11/22%). O teste foi escolhido para conter a cheia extrema de maio/2024. `fixar_semente` trava as sementes de `random`, `numpy` e `torch`."),
    "Dados": ("2.2 Dados e protocolo anti-vazamento",
              "Tudo o que é *ajustado* usa só o treino:\n"
              "* **filtro de leituras impossíveis**: limites calculados com os quantis do treino (remove picos falsos de sensor);\n"
              "* **preenchimento de falhas** só para frente (repete o último valor por até 6 h) — nunca usa valor futuro;\n"
              "* **padronização** (média e desvio) calculada só no treino e aplicada em validação e teste;\n"
              "* **janelas com purga**: uma janela só entra numa partição se a entrada e as 24 h de saída estiverem inteiras nela.\n\n"
              "O modelo aprende a **variação** do nível em relação à última hora conhecida (e não o nível absoluto), porque a série muda de patamar entre estiagem e cheia."),
    "Pré-processamento por janela (ablação)": ("2.3 Pré-processamento do estudo de ablação",
              "Três versões da mesma entrada:\n"
              "* **Bruto**: os canais padronizados, sem transformação;\n"
              "* **STL** (decomposição): o nível do alvo é separado em tendência, ciclo diário (24 h) e resíduo;\n"
              "* **Wavelet** (domínio da frequência): o nível do alvo é separado em uma parte lenta e três faixas de detalhe, da mais lenta à mais rápida (a mais rápida concentra o ruído).\n\n"
              "As duas técnicas são aplicadas **dentro de cada janela de 72 h**, isto é, usam só o passado daquela previsão. Assim não há nada a ser 'ajustado' com dados de validação ou teste."),
    "Métricas": ("2.4 Métricas",
                 "MAE e RMSE em cm; **MASE** (erro dividido pelo erro de repetir o valor da hora anterior no treino) no lugar do MAPE, porque o nível é medido a partir de uma cota arbitrária (até 250 m) e o erro percentual ficaria artificialmente pequeno; **DTW**, que compara o formato da curva prevista com a real mesmo com pequenos atrasos; e o teste de **Diebold–Mariano**, que diz se a diferença entre dois modelos é estatisticamente significativa."),
    "Baselines ingênuas": ("2.5 Baselines ingênuas",
                           "**Persistência**: repetir o último nível conhecido nas 24 h seguintes. **Persistência sazonal**: repetir o nível de 24 h antes."),
    "Modelos tabulares": ("2.6 Modelos",
                          "**Tabulares** (Árvore de Decisão e XGBoost): recebem a janela de 72 h 'achatada' em colunas de atrasos (lags)."),
    "Modelos profundos (PyTorch)": ("",
              "**Redes profundas (PyTorch)**, todas recebendo um tensor (amostras, 72 h, canais) e devolvendo 24 valores:\n"
              "* **CNN-1D**: duas camadas convolucionais e uma camada densa;\n"
              "* **WaveNet**: convoluções causais (só olham para trás) com dilatação 1, 2, 4, 8, 16, 32, portas e conexões residuais;\n"
              "* **SimpleRNN, LSTM e GRU**: redes recorrentes, a saída sai do último estado;\n"
              "* **CNN-GRU (híbrido)**: uma convolução extrai padrões locais e reduz a sequência pela metade, e uma GRU lê o resultado;\n"
              "* **Bônus – DLinear**: separa tendência e variação com média móvel e usa camadas lineares (modelo muito leve);\n"
              "* **Bônus – PatchTST**: corta cada canal em pedaços (*patches*) de 16 h e usa um Transformer.\n\n"
              "Treino: otimizador Adam, erro quadrático médio, até 80 épocas, com parada antecipada quando a validação não melhora por 10 épocas (*early stopping*)."),
}
for i in range(1, len(partes), 2):
    tit, txt = textos.get(partes[i].strip(), (partes[i].strip(), ""))
    md((f"### {tit}\n" if tit else "") + txt)
    code(partes[i + 1])

# ============================================================================
md("""
## 3. Olhando os dados
""")
code("""
df, info = carregar(SERIES, INFO)
info = info.set_index("codigo")
cfg = Config(); cfg.threads = THREADS
print(f"{df.shape[0]} horas, de {df.index[0]} a {df.index[-1]}; {df.shape[1]} colunas")
for a in ALVOS:
    al, vz, pv = colunas_do_alvo(df, info.loc[a].to_dict() | {"codigo": a}, cfg)
    print(f"{a} ({info.loc[a, 'nome']}, {info.loc[a, 'rio']}): vizinhas {vz} | chuva {pv}")
df[ALVOS].describe().round(1)
""")
code("""
import matplotlib.pyplot as plt
fig, axs = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
for ax, a in zip(axs, ALVOS):
    ax.plot(df.index, df[a] / 100, lw=0.6)
    ax.axvspan(pd.Timestamp(cfg.inicio_val), pd.Timestamp(cfg.inicio_teste), color="orange", alpha=0.2)
    ax.axvspan(pd.Timestamp(cfg.inicio_teste), df.index[-1], color="green", alpha=0.15)
    ax.set_ylabel(f"{a}\\n(m)")
axs[0].set_title("Nível bruto (antes da limpeza) — laranja: validação, verde: teste")
plt.tight_layout(); plt.show()
""")

# ============================================================================
md("""
## 4. Caracterização temporal (só com o treino)
* **ADF / KPSS**: testes de estacionariedade. O ADF rejeita a raiz unitária e o KPSS rejeita a estacionariedade, o que é típico de uma série com regimes (estiagem e cheia).
* **Autocorrelação** em 1 h, 24 h e 168 h: mede a memória da série.
* **Força sazonal e de tendência** (STL com período de 24 h): de 0 (ausente) a 1 (dominante).
* **Defasagem** em que vizinhas e chuva mais se correlacionam com a variação do alvo: é o tempo de viagem da água.
""")
c = carac.split("import dtsf\n", 1)[1]
c = c.replace("dtsf.", "").replace("series, info_csv, saida = sys.argv[1], sys.argv[2], sys.argv[3]\nalvos = sys.argv[4:]",
                                   "series, info_csv, saida, alvos = SERIES, INFO, \"resultados\", ALVOS")
c = c.replace("df, info = carregar(series, info_csv)\ninfo = info.set_index(\"codigo\")\n", "")
c = c.replace("print(pd.DataFrame(linhas).T.to_string())", "pd.DataFrame(linhas).set_index(\"estacao\").T")
code("from statsmodels.tsa.stattools import adfuller, kpss, acf\nfrom statsmodels.tsa.seasonal import STL\n" + c)

# ============================================================================
md("""
## 5. Verificações automáticas contra vazamento
As asserções abaixo falham se alguma janela de treino tocar a validação, se alguma janela de validação tocar o teste ou se a padronização usar dados fora do treino.
""")
code("""
for a in ALVOS:
    al, vz, pv = colunas_do_alvo(df, info.loc[a].to_dict() | {"codigo": a}, cfg)
    b = preparar(df, al, vz, pv, cfg)
    t = b.tempos
    fim_treino = t[b.idx["treino"] + cfg.H].max()
    fim_val = t[b.idx["val"] + cfg.H].max()
    ini_val, ini_teste = t[b.idx["val"]].min(), t[b.idx["teste"]].min()
    assert fim_treino < pd.Timestamp(cfg.inicio_val), "saída de treino invade a validação"
    assert fim_val < pd.Timestamp(cfg.inicio_teste), "saída de validação invade o teste"
    assert ini_val >= pd.Timestamp(cfg.inicio_val) and ini_teste >= pd.Timestamp(cfg.inicio_teste)
    # a padronização foi ajustada só no treino: média ~0 e desvio ~1 nas linhas de treino
    linhas_tr = t < pd.Timestamp(cfg.inicio_val)
    assert np.allclose(np.nanmean(b.Xs[linhas_tr], axis=0), 0, atol=1e-6)
    print(f"{a}: OK | janelas treino/val/teste = {len(b.idx['treino'])}/{len(b.idx['val'])}/{len(b.idx['teste'])}"
          f" | última saída do treino {fim_treino} | leituras espúrias removidas {b.removidos}")
""")

# ============================================================================
md("""
## 6. Como o pré-processamento enxerga uma janela
Exemplo de uma janela de 72 h da estação principal na subida da cheia de nov/2023 (treino): o sinal bruto padronizado, a decomposição STL e a decomposição wavelet.
""")
code("""
a = ALVOS[0]
al, vz, pv = colunas_do_alvo(df, info.loc[a].to_dict() | {"codigo": a}, cfg)
b = preparar(df, al, vz, pv, cfg)
t_or = b.tempos[b.idx["treino"]]
k = int(np.argmin(np.abs(t_or - pd.Timestamp("2023-11-17 12:00"))))
jan = _janelas_brutas(b, "treino", cfg.L)[k, :, 0]
stl = _stl_janela(jan, cfg.periodo_stl); wav = _wav_janela(jan, cfg.wavelet, cfg.nivel_wav)
fig, axs = plt.subplots(1, 3, figsize=(13, 3))
axs[0].plot(jan); axs[0].set_title("bruto (padronizado)")
for nome, s in zip(["tendência", "sazonal 24 h", "resíduo"], stl.T): axs[1].plot(s, label=nome)
for nome, s in zip(["aproximação A3", "detalhe D3", "detalhe D2", "detalhe D1 (rápido)"], wav.T): axs[2].plot(s, label=nome)
axs[1].set_title("STL"); axs[2].set_title("wavelet db4, nível 3")
for ax in axs[1:]: ax.legend(fontsize=7)
for ax in axs: ax.set_xlabel("hora dentro da janela")
plt.tight_layout(); plt.show()
""")

# ============================================================================
md("""
## 7. Treino e avaliação de todos os modelos
3 estações × 3 versões de entrada × 10 modelos, mais as 2 baselines. Os hiperparâmetros abaixo foram escolhidos por busca em grade na validação da estação principal com a entrada bruta (redes: 32 ou 64 unidades e taxa de aprendizado 0,001 ou 0,003; árvore: profundidade 6/10/16/livre e folha mínima 5/20/80; XGBoost: profundidade 4/6 e taxa 0,03/0,1) e depois fixados para os demais casos. Com `REFAZER_BUSCA = True` a busca é refeita.

O laço grava cada resultado em `resultados/metricas.csv` assim que termina; se a execução cair, rode a célula de novo e ela continua de onde parou.
""")
corpo = execu.split('import dtsf  # noqa: E402\n', 1)[1]
corpo = corpo.replace('if __name__ == "__main__":\n    main()\n', "").replace("dtsf.", "")
corpo = corpo.replace('''    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--alvos", nargs="+", required=True)
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--rapido", action="store_true", help="teste de fumaça")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()''', '''    import types
    args = types.SimpleNamespace(series=SERIES, info=INFO, alvos=ALVOS, saida="resultados", rapido=False, threads=THREADS)''')
assert "types.SimpleNamespace" in corpo
code("import argparse\n" + corpo)
code("""
HIPERPARAMETROS = {
    "Árvore de Decisão": {"max_depth": 10, "min_samples_leaf": 20},
    "XGBoost": {"max_depth": 4, "learning_rate": 0.1},
    "CNN-1D": {"oc": 64, "lr": 0.003}, "WaveNet": {"oc": 64, "lr": 0.003},
    "SimpleRNN": {"oc": 64, "lr": 0.003}, "LSTM": {"oc": 64, "lr": 0.003},
    "GRU": {"oc": 32, "lr": 0.001}, "CNN-GRU": {"oc": 32, "lr": 0.001},
    "DLinear": {"oc": 0, "lr": 0.003}, "PatchTST": {"oc": 64, "lr": 0.003},
}
if RECALCULAR:
    import shutil
    shutil.rmtree("resultados", ignore_errors=True); os.makedirs("resultados")
    if not REFAZER_BUSCA:
        json.dump(HIPERPARAMETROS, open("resultados/hiperparametros.json", "w"), indent=1)
    t0 = time.time()
    main()
    print(f"tempo total: {(time.time() - t0) / 60:.1f} min")
else:
    print("RECALCULAR = False: usando os resultados já existentes em resultados/")
""")

# ============================================================================
md("""
## 8. Resultados
A função abaixo gera todas as tabelas (`resultados/*.csv`) e figuras (`figuras/*.png`) do artigo.
""")
corpo = figs.split('import dtsf  # noqa: E402\n', 1)[1]
corpo = "\n".join(l for l in corpo.splitlines() if not l.startswith("from dtsf import"))
corpo = corpo.replace('if __name__ == "__main__":\n    main()', "")
corpo = corpo.replace("dtsf.", "").replace("def main():", "def gerar_figuras():")
corpo = corpo.replace('''    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--res", default="resultados")
    ap.add_argument("--fig", default="figuras")
    a = ap.parse_args()''', '''    import types
    a = types.SimpleNamespace(series=SERIES, info=INFO, res="resultados", fig="figuras")''')
assert "types.SimpleNamespace" in corpo
code("import matplotlib\nimport matplotlib.dates\n" + corpo.replace('matplotlib.use("Agg")\n', ""))
code("_ = gerar_figuras()\nfrom IPython.display import Image, display\npd.set_option('display.width', 220)")

md("""
### 8.1 Tabela geral (entrada bruta)
MAE, RMSE, MASE, DTW e MAE na cheia de maio/2024 para cada modelo e estação. A persistência é a referência mínima: todo modelo útil precisa errar menos que ela.
""")
code("""
m = pd.read_csv("resultados/metricas.csv", dtype={"estacao": str})
geral = m[m.variante.isin(["-", "bruto"])].pivot_table(index="modelo", columns="estacao", values=["MAE", "RMSE", "MAE_cheia"])
ordem = [x for x in ORDEM if x in geral.index]
display(geral.reindex(ordem).round(1))
display(pd.read_csv("resultados/tabela_geral.csv").round(2))
""")
md("""
### 8.2 Estudo de ablação (com × sem pré-processamento)
MAE médio das três estações com entrada bruta, com STL e com wavelet; variação percentual em relação ao bruto (negativo = melhora); em quantas estações cada técnica melhorou; e o teste de Diebold–Mariano (p < 0,05) entre a variante e o bruto.
""")
code("""
display(pd.read_csv("resultados/tabela_ablacao.csv", index_col=0).round(2))
dv = pd.read_csv("resultados/dm_variante_vs_bruto.csv", dtype={"estacao": str})
dv["resultado"] = np.where(dv.p >= 0.05, "sem diferença", np.where(dv.DM < 0, "variante melhor", "variante pior"))
display(dv.pivot_table(index="modelo", columns=["variante", "estacao"], values="resultado", aggfunc="first"))
display(Image("figuras/fig5_ablacao.png", width=450))
""")
md("""
### 8.3 Curvas de aprendizado (treino × validação)
A linha pontilhada marca a época que o *early stopping* restaurou. A validação piora cedo enquanto o treino continua caindo: o treino tem as cheias de 2023 e a validação (verão de 2024) quase não tem eventos.
""")
code('display(Image("figuras/fig2_aprendizado.png", width=700))')
md("""
### 8.4 Erro ao longo do horizonte (+1 a +24 h) e a cheia de maio/2024
""")
code("""
display(Image("figuras/fig3_horizonte.png", width=900))
display(Image("figuras/fig4_cheia.png", width=600))
h = pd.read_csv("resultados/mae_por_horizonte.csv", dtype={"estacao": str})
h = h[h.variante.isin(["-", "bruto"])].pivot_table(index="modelo", columns="h", values="MAE", aggfunc="mean")
display(h.reindex([x for x in ORDEM if x in h.index])[[1, 3, 6, 12, 18, 24]].round(1))
""")
md("""
### 8.5 Diebold–Mariano contra a persistência (h = 1, 6 e 24 h)
DM negativo com p < 0,05: o modelo é significativamente melhor que a persistência; positivo: significativamente pior.
""")
code("""
dm = pd.read_csv("resultados/diebold_mariano.csv", dtype={"estacao": str})
dm = dm[dm.variante == "bruto"]
dm["sinal"] = np.where(dm.p >= 0.05, "=", np.where(dm.DM < 0, "melhor", "pior"))
display(dm.pivot_table(index="modelo", columns=["estacao", "h"], values="sinal", aggfunc="first"))
""")
md("""
### 8.6 Custo computacional (bônus)
""")
code("""
custo = m[m.variante == "bruto"].groupby("modelo")[["parametros", "tempo_s", "epocas", "MAE"]].mean()
display(custo.reindex([x for x in ORDEM if x in custo.index]).round(1))
""")
md("""
## 9. Conclusões
* As redes erram de 11% a 30% menos que a persistência. O ganho é maior entre 3 e 12 h à frente e quase desaparece em 24 h.
* A WaveNet foi o modelo mais regular. A GRU chegou perto com 30 vezes menos parâmetros.
* STL e wavelet **não** trouxeram ganho consistente. As séries são suaves e quase não têm ciclo diário, então decompor o próprio sinal acrescenta pouca informação. O que mais ajuda são as estações vizinhas e a chuva, que chegam antes ao alvo.
* Com 24 h de antecedência, no pico da cheia do rio Uruguai, nenhum modelo superou a persistência. A informação do passado não anuncia o evento com um dia de antecedência, e a previsão de chuva seria o próximo passo.
* Bônus: o DLinear (4 mil parâmetros, segundos de treino) foi o melhor no rio Uruguai. O PatchTST custou 50 vezes mais tempo e não compensou.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["colab"] = {"provenance": [], "toc_visible": True}
nbf.write(nb, "notebooks/trabalho_final_colab.ipynb")
print("ok", len(C), "células")
