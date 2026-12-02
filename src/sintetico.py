"""Gera uma base SINTÉTICA no mesmo formato da base real, só para testar o pipeline.
Nenhum resultado do artigo vem daqui."""
import numpy as np
import pandas as pd


def gerar(caminho_csv, caminho_info, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2022-07-01 00:00", "2024-09-30 23:00", freq="h")
    n = len(t)
    chuvas = {}
    for k in range(3):
        p = np.zeros(n)
        ev = rng.random(n) < 0.01
        p[ev] = rng.gamma(2, 4, ev.sum())
        p = np.convolve(p, np.ones(6) / 2, mode="same")
        for a, b in [("2023-09-03", "2023-09-06"), ("2023-11-15", "2023-11-19"), ("2024-04-29", "2024-05-05")]:
            m = (t >= a) & (t <= b)
            p[m] += rng.gamma(3, 3, m.sum())
        chuvas[f"P_{2650000 + k}"] = p
    chuva_media = np.mean(list(chuvas.values()), axis=0)
    niveis = {}
    base_q = np.convolve(chuva_media, np.exp(-np.arange(200) / 40.0), mode="full")[:n]
    for j, cod in enumerate(["86125500", "86306000", "86406000", "86405000", "86402000", "87230000", "87382000"]):
        atraso = 3 * j
        q = np.roll(base_q, atraso) * (1 + 0.2 * j)
        nivel = 1000 * (j + 1) + 30 * q ** 0.7 + 5 * np.sin(2 * np.pi * np.arange(n) / 24 + j) + rng.normal(0, 1, n).cumsum() * 0.05
        nivel = np.round(nivel)
        falha = rng.random(n) < 0.002
        for i in np.where(falha)[0]:
            nivel[i:i + rng.integers(1, 48)] = np.nan
        niveis[cod] = nivel
    df = pd.DataFrame({"datahora": t.strftime("%Y-%m-%d %H:00"), **niveis, **chuvas})
    df.to_csv(caminho_csv, index=False)
    info = pd.DataFrame({
        "codigo": ["86125500", "86405000", "87230000"],
        "nome": ["Alvo A", "Alvo B", "Alvo C"],
        "rio": ["sint"] * 3, "sub_bacia": [86, 86, 87], "lat": [0, 0, 0], "lon": [0, 0, 0],
        "vizinhas": ["86306000;86406000;86405000", "86406000;86402000;86125500", "87382000;86402000"],
        "pluviometros": ["P_2650000;P_2650001", "P_2650001;P_2650002", "P_2650002"],
    })
    info.to_csv(caminho_info, index=False)


if __name__ == "__main__":
    gerar("dados/series_sintetico.csv", "dados/estacoes_sintetico.csv")
