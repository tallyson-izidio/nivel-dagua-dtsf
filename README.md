# Previsão do nível d'água em rios do RS com redes neurais

Trabalho final de **Tópicos Especiais ESSC – IA Aplicada a Séries Temporais** (PPgCC UERN/UFERSA).

O trabalho prevê o nível d'água de três estações fluviométricas do Rio Grande do Sul para as próximas 24 horas, com base de dados pública do IPH/UFRGS ([Zenodo 10.5281/zenodo.16929471](https://doi.org/10.5281/zenodo.16929471)). São comparados 10 modelos e duas técnicas de pré-processamento (STL e wavelet), num estudo de ablação.

## Como rodar (Google Colab)
Abra `notebooks/trabalho_final_colab.ipynb` no Colab e use **Ambiente de execução → Executar tudo**. O notebook:
1. instala o que falta e baixa os dados deste repositório (ou pede o upload dos dois CSVs de `dados/`);
2. caracteriza as séries, verifica automaticamente que não há vazamento de informação do futuro e mostra o pré-processamento;
3. treina todos os modelos (cerca de 1h15 em CPU) e gera todas as tabelas e figuras do artigo.

As sementes são fixas e o treino usa 1 núcleo, então os números coincidem com os do artigo. O notebook já está salvo com as saídas da execução completa.

Abrir direto no Colab:
`https://colab.research.google.com/github/tallyson-izidio/nivel-dagua-dtsf/blob/main/notebooks/trabalho_final_colab.ipynb`

## Estrutura
```
notebooks/trabalho_final_colab.ipynb   notebook Colab autocontido, executado, com todas as saídas
artigo/                                artigo no template SBC (PDF, Word e LaTeX)
dados/series_nivel_horario.csv         séries horárias de nível (cm) e chuva (mm/h), 07/2022 a 09/2024
dados/estacoes_info.csv                estações-alvo, vizinhas e pluviômetros
resultados/                            métricas, erro por horizonte, curvas de treino, testes estatísticos
figuras/                               figuras do artigo
src/dtsf.py                            pipeline (dados, anti-vazamento, pré-processamento, modelos, métricas)
src/executar.py                        roda todos os experimentos pela linha de comando
src/figuras.py, src/figuras_sbc.py     tabelas e figuras
src/caracterizacao.py                  testes ADF/KPSS, autocorrelação, força sazonal, atrasos
src/montar_colab.py                    gera o notebook a partir dos módulos
```

## Rodar fora do Colab
```bash
pip install torch xgboost scikit-learn statsmodels PyWavelets pandas matplotlib
python src/executar.py --series dados/series_nivel_horario.csv --info dados/estacoes_info.csv \
    --alvos 86125500 74100000 72810000 --saida resultados --threads 1
python src/figuras.py --series dados/series_nivel_horario.csv --info dados/estacoes_info.csv --res resultados --fig figuras
```

## Resumo do protocolo
* Entrada: últimas 72 h do nível do alvo, de até 5 vizinhas e da chuva de 3 pluviômetros. Saída: as 24 h seguintes.
* Divisão cronológica: treino até 31/12/2023, validação de 01/01 a 31/03/2024 e teste de 01/04 a 30/09/2024 (contém a cheia de maio/2024).
* Anti-vazamento: padronização e filtro de leituras impossíveis ajustados só no treino; falhas preenchidas só para frente (até 6 h); janelas com purga entre os períodos; STL e wavelet calculados dentro de cada janela, só com o passado.
* Métricas: MAE, RMSE, MASE, DTW, MAE por hora à frente, MAE na cheia e teste de Diebold–Mariano.

## Principais resultados (teste, abr–set/2024)
| Estação | Persistência (MAE, cm) | Melhor modelo | MAE (cm) | Redução |
|---|---|---|---|---|
| 86125500 – rio da Prata | 17,6 | WaveNet + wavelet | 15,7 | 11% |
| 74100000 – rio Uruguai | 45,5 | DLinear | 35,8 | 21% |
| 72810000 – rio do Peixe | 8,5 | WaveNet + wavelet | 6,0 | 30% |

* O ganho das redes é maior entre 3 e 12 horas à frente; em 24 horas os modelos quase empatam com a persistência.
* STL e wavelet não trouxeram ganho consistente (de −4% a +5% no MAE médio).
