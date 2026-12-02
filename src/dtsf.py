"""Pipeline do trabalho final: previsão multi-passo do nível d'água (H = 24 h)
com estudo de ablação de pré-processamento (STL e wavelet) e 10 arquiteturas.

Garantias anti-vazamento:
  * divisão estritamente cronológica pela ORIGEM da previsão, com purga: uma janela
    só pertence a uma partição se entrada e saída estão dentro dela (a entrada pode
    olhar para trás, nunca a saída para frente);
  * escalonamento (média/desvio) ajustado só nas linhas de treino;
  * preenchimento de lacunas só para frente (ffill causal, limite de 6 h);
  * STL e wavelet calculados DENTRO de cada janela de entrada (só passado), logo
    não usam nenhum valor posterior à origem t.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pywt
from statsmodels.tsa.seasonal import STL

# ----------------------------------------------------------------------------
# Configuração
# ----------------------------------------------------------------------------


@dataclass
class Config:
    L: int = 72                     # janela de entrada (h)
    H: int = 24                     # horizonte (h)
    inicio_val: str = "2024-01-01"
    inicio_teste: str = "2024-04-01"
    fim: str = "2024-09-30 23:00"
    cheia_ini: str = "2024-04-29"   # janela do evento extremo dentro do teste
    cheia_fim: str = "2024-06-15"
    ffill_lim: int = 6
    filtro_espurio: bool = True     # remove leituras fora do envelope plausível do treino
    max_viz: int = 5
    max_pluv: int = 3
    seed: int = 42
    periodo_stl: int = 24
    wavelet: str = "db4"
    nivel_wav: int = 3
    epocas: int = 80
    paciencia: int = 10
    batch: int = 128
    threads: int = 2
    extra: dict = field(default_factory=dict)


def fixar_semente(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------


def carregar(csv_series: str, csv_info: str):
    df = pd.read_csv(csv_series, dtype={"datahora": str}, encoding="utf-8-sig")
    df["datahora"] = pd.to_datetime(df["datahora"])
    df = df.set_index("datahora").sort_index()
    df.columns = [str(c) for c in df.columns]
    df = df.asfreq("h")
    info = pd.read_csv(csv_info, dtype=str, encoding="utf-8-sig", encoding_errors="replace")
    return df, info


def colunas_do_alvo(df, info_row, cfg: Config):
    alvo = str(info_row["codigo"])
    viz = [v for v in str(info_row.get("vizinhas", "")).split(";") if v and v in df.columns and v != alvo]
    pluv = [p for p in str(info_row.get("pluviometros", "")).split(";") if p and p in df.columns]
    return alvo, viz[: cfg.max_viz], pluv[: cfg.max_pluv]


@dataclass
class Bloco:
    """Tudo o que um modelo precisa para uma estação."""
    alvo: str
    canais: list
    Xs: np.ndarray          # série escalonada (n, C)
    y: np.ndarray           # nível do alvo em cm (n,)
    tempos: pd.DatetimeIndex
    idx: dict               # partição -> posições t (origem)
    escala_dif: np.ndarray  # desvio de y[t+h]-y[t] no treino, por h
    mase_escala: float      # MAE da persistência 1 passo no treino
    n_pluv: int
    removidos: dict = field(default_factory=dict)


def preparar(df, alvo, viz, pluv, cfg: Config) -> Bloco:
    cols = [alvo] + viz + pluv
    X = df.loc[:cfg.fim, cols].astype(float).copy()
    t_val, t_teste = pd.Timestamp(cfg.inicio_val), pd.Timestamp(cfg.inicio_teste)
    removidos = {}
    if cfg.filtro_espurio:
        # Leituras espúrias de nível (picos isolados de dezenas de metros, quedas a ~0):
        # envelope [q0,1% - A, q99,9% + A], A = q99,9% - q0,1%, com quantis SÓ do treino.
        for c in [alvo] + viz:
            tr = X.loc[X.index < t_val, c]
            q1, q9 = tr.quantile(0.001), tr.quantile(0.999)
            amp = q9 - q1
            fora = (X[c] < q1 - amp) | (X[c] > q9 + amp)
            removidos[c] = int(fora.sum())
            X.loc[fora, c] = np.nan
    X = X.ffill(limit=cfg.ffill_lim)                  # só para frente: causal
    for p in pluv:                                     # chuva: transformação fixa
        X[p] = np.log1p(X[p].clip(lower=0))
    tempos = X.index
    v = X.values
    n, C = v.shape
    L, H = cfg.L, cfg.H

    # escalonamento ajustado SÓ no treino
    treino_linhas = tempos < t_val
    mu = np.nanmean(v[treino_linhas], axis=0)
    sd = np.nanstd(v[treino_linhas], axis=0)
    sd[sd == 0] = 1.0
    Xs = (v - mu) / sd

    # janelas válidas: sem NaN na entrada (todos os canais) e na saída do alvo
    ok = ~np.isnan(v).any(axis=1)
    oky = ~np.isnan(v[:, 0])
    cs_ok = np.concatenate([[0], np.cumsum(ok)])
    cs_y = np.concatenate([[0], np.cumsum(oky)])
    t_all = np.arange(L - 1, n - H)
    ent_ok = (cs_ok[t_all + 1] - cs_ok[t_all + 1 - L]) == L
    sai_ok = (cs_y[t_all + H + 1] - cs_y[t_all + 1]) == H
    t_ok = t_all[ent_ok & sai_ok]

    origem = tempos[t_ok]
    fim_saida = tempos[t_ok + H]
    idx = {
        "treino": t_ok[(fim_saida < t_val)],
        "val": t_ok[(origem >= t_val) & (fim_saida < t_teste)],
        "teste": t_ok[(origem >= t_teste)],
    }
    y = v[:, 0].copy()
    tr = idx["treino"]
    dif = np.stack([y[tr + h] - y[tr] for h in range(1, H + 1)], axis=1)
    escala_dif = dif.std(axis=0)
    escala_dif[escala_dif == 0] = 1.0
    yt = y[tempos < t_val]
    mase = np.nanmean(np.abs(np.diff(yt)))
    return Bloco(alvo, cols, Xs, y, tempos, idx, escala_dif, float(mase), len(pluv), removidos)


# ----------------------------------------------------------------------------
# Pré-processamento por janela (ablação)
# ----------------------------------------------------------------------------


def _janelas_brutas(b: Bloco, part: str, L: int):
    t = b.idx[part]
    offs = np.arange(-L + 1, 1)
    return b.Xs[t[:, None] + offs[None, :], :]          # (N, L, C)


def _stl_janela(x, periodo):
    r = STL(x, period=periodo, robust=False).fit()
    return np.stack([r.trend, r.seasonal, r.resid], axis=-1)


def _wav_janela(x, wavelet, nivel):
    comps = pywt.mra(x, wavelet, level=nivel, transform="dwt", mode="symmetric")
    return np.stack(comps, axis=-1)                       # A_n, D_n, ..., D_1


def construir_entrada(b: Bloco, part: str, variante: str, cfg: Config, cache: dict | None = None):
    """Retorna tensor (N, L, C') para a variante pedida.
    bruto   : canais escalonados.
    stl     : canal do alvo substituído por tendência, sazonal (24 h) e resíduo.
    wavelet : canal do alvo substituído pela análise multirresolução (db4, nível 3).
    stl_wav : alvo -> STL (T, S, R) + detalhes wavelet D1..D3.
    Tudo calculado dentro da janela (só passado)."""
    chave = (b.alvo, part, variante)
    if cache is not None and chave in cache:
        return cache[chave]
    W = _janelas_brutas(b, part, cfg.L)
    if variante == "bruto":
        out = W
    else:
        alvo = W[:, :, 0]
        partes = []
        if variante in ("stl", "stl_wav"):
            partes.append(np.stack([_stl_janela(a, cfg.periodo_stl) for a in alvo]))
        if variante in ("wavelet", "stl_wav"):
            wv = np.stack([_wav_janela(a, cfg.wavelet, cfg.nivel_wav) for a in alvo])
            partes.append(wv if variante == "wavelet" else wv[:, :, 1:])
        out = np.concatenate(partes + [W[:, :, 1:]], axis=-1)
    out = out.astype(np.float32)
    if cache is not None:
        cache[chave] = out
    return out


def alvo_escalonado(b: Bloco, part: str, H: int):
    t = b.idx[part]
    dif = np.stack([b.y[t + h] - b.y[t] for h in range(1, H + 1)], axis=1)
    return (dif / b.escala_dif).astype(np.float32)


def para_nivel(b: Bloco, part: str, pred_esc: np.ndarray):
    t = b.idx[part]
    return b.y[t][:, None] + pred_esc * b.escala_dif[None, :]


def verdade(b: Bloco, part: str, H: int):
    t = b.idx[part]
    return np.stack([b.y[t + h] for h in range(1, H + 1)], axis=1)


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------


def dtw_lote(a: np.ndarray, b: np.ndarray):
    """DTW (custo absoluto) entre pares de sequências, vetorizado no lote. a, b: (N, H)."""
    N, H = a.shape
    custo = np.abs(a[:, :, None] - b[:, None, :])
    D = np.full((N, H + 1, H + 1), np.inf)
    D[:, 0, 0] = 0
    for i in range(1, H + 1):
        for j in range(1, H + 1):
            D[:, i, j] = custo[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, H, H] / H


def metricas(y_true, y_pred, mase_escala, tempos_origem=None, cfg: Config | None = None):
    e = y_pred - y_true
    out = {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MASE": float(np.mean(np.abs(e)) / mase_escala),
        "DTW": float(np.mean(dtw_lote(y_pred[::3], y_true[::3]))),
        "MAE_h1": float(np.mean(np.abs(e[:, 0]))),
        "MAE_h24": float(np.mean(np.abs(e[:, -1]))),
    }
    if tempos_origem is not None and cfg is not None:
        m = (tempos_origem >= pd.Timestamp(cfg.cheia_ini)) & (tempos_origem <= pd.Timestamp(cfg.cheia_fim))
        if m.sum() > 0:
            out["MAE_cheia"] = float(np.mean(np.abs(e[m])))
            out["RMSE_cheia"] = float(np.sqrt(np.mean(e[m] ** 2)))
            out["MAE_resto"] = float(np.mean(np.abs(e[~m])))
    return out


def dm_teste(e1, e2, h=1):
    """Diebold-Mariano (perda absoluta), com correção de Harvey et al. Retorna (estat, p)."""
    from scipy import stats
    d = np.abs(e1) - np.abs(e2)
    n = len(d)
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm *= k
    p = 2 * stats.t.sf(np.abs(dm), df=n - 1)
    return float(dm), float(p)


# ----------------------------------------------------------------------------
# Baselines ingênuas
# ----------------------------------------------------------------------------


def persistencia(b: Bloco, part: str, H: int):
    t = b.idx[part]
    return np.repeat(b.y[t][:, None], H, axis=1)


def persistencia_sazonal(b: Bloco, part: str, H: int, s: int = 24):
    t = b.idx[part]
    h = np.arange(1, H + 1)
    pos = t[:, None] + h[None, :] - s * np.ceil(h / s).astype(int)[None, :]
    return b.y[pos]


# ----------------------------------------------------------------------------
# Modelos tabulares
# ----------------------------------------------------------------------------


def achatar(W):
    return W.reshape(W.shape[0], -1)


def treinar_arvore(Xtr, ytr, Xva, yva, grade, seed):
    from sklearn.tree import DecisionTreeRegressor
    melhor = None
    for prof in grade.get("max_depth", [8]):
        for folha in grade.get("min_samples_leaf", [20]):
            m = DecisionTreeRegressor(max_depth=prof, min_samples_leaf=folha, random_state=seed).fit(Xtr, ytr)
            l = float(np.mean((m.predict(Xva) - yva) ** 2))
            if melhor is None or l < melhor[0]:
                melhor = (l, m, {"max_depth": prof, "min_samples_leaf": folha})
    return melhor[1], melhor[2], {"val_mse": melhor[0]}


def treinar_xgb(Xtr, ytr, Xva, yva, grade, seed, threads=2):
    import xgboost as xgb
    melhor = None
    for prof in grade.get("max_depth", [6]):
        for lr in grade.get("learning_rate", [0.05]):
            m = xgb.XGBRegressor(
                n_estimators=2000, max_depth=prof, learning_rate=lr, subsample=0.8,
                colsample_bytree=0.5, tree_method="hist", multi_strategy="multi_output_tree",
                early_stopping_rounds=40, random_state=seed, n_jobs=threads, eval_metric="rmse")
            m.fit(Xtr, ytr, eval_set=[(Xtr[::5], ytr[::5]), (Xva, yva)], verbose=False)
            l = float(np.mean((m.predict(Xva) - yva) ** 2))
            if melhor is None or l < melhor[0]:
                ev = m.evals_result()
                hist = {"treino": [x ** 2 for x in ev["validation_0"]["rmse"]],
                        "val": [x ** 2 for x in ev["validation_1"]["rmse"]]}
                melhor = (l, m, {"max_depth": prof, "learning_rate": lr, "n_arvores": int(m.best_iteration) + 1}, hist)
    return melhor[1], melhor[2], {"val_mse": melhor[0], "hist": melhor[3]}


# ----------------------------------------------------------------------------
# Modelos profundos (PyTorch)
# ----------------------------------------------------------------------------

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, C, L, H, oc=32, k=5, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(C, oc, k, padding=k // 2), nn.ReLU(),
            nn.Conv1d(oc, oc, k, padding=k // 2), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(drop))
        self.head = nn.Linear(oc * (L // 2), H)

    def forward(self, x):                       # x: (B, L, C)
        z = self.net(x.transpose(1, 2))
        return self.head(z.flatten(1))


class _CausalConv(nn.Conv1d):
    def __init__(self, cin, cout, k, d):
        super().__init__(cin, cout, k, dilation=d)
        self.pad = (k - 1) * d

    def forward(self, x):
        return super().forward(nn.functional.pad(x, (self.pad, 0)))


class WaveNet(nn.Module):
    """Convoluções causais dilatadas (d = 1, 2, 4, 8, 16, 32), ativação com portas,
    conexões residuais e de salto (van den Oord et al., 2016)."""
    def __init__(self, C, L, H, oc=32, k=2, dils=(1, 2, 4, 8, 16, 32), drop=0.1):
        super().__init__()
        self.inp = nn.Conv1d(C, oc, 1)
        self.filt = nn.ModuleList([_CausalConv(oc, oc, k, d) for d in dils])
        self.gate = nn.ModuleList([_CausalConv(oc, oc, k, d) for d in dils])
        self.res = nn.ModuleList([nn.Conv1d(oc, oc, 1) for _ in dils])
        self.skip = nn.ModuleList([nn.Conv1d(oc, oc, 1) for _ in dils])
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(oc, oc), nn.ReLU(), nn.Linear(oc, H))

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        s = 0
        for f, g, r, sk in zip(self.filt, self.gate, self.res, self.skip):
            z = torch.tanh(f(h)) * torch.sigmoid(g(h))
            s = s + sk(z)
            h = h + r(z)
        return self.head(self.drop(s[:, :, -1]))


class Recorrente(nn.Module):
    def __init__(self, C, L, H, tipo="LSTM", oc=64, camadas=1, drop=0.1):
        super().__init__()
        cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[tipo]
        self.rnn = cls(C, oc, num_layers=camadas, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(oc, H)

    def forward(self, x):
        z, _ = self.rnn(x)
        return self.head(self.drop(z[:, -1]))


class CNNGRU(nn.Module):
    """Conv1D como extrator local e subamostrador (pool 2) seguido de GRU."""
    def __init__(self, C, L, H, oc=64, k=3, drop=0.1):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(C, 32, k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2))
        self.gru = nn.GRU(32, oc, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(oc, H)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        z, _ = self.gru(z)
        return self.head(self.drop(z[:, -1]))


class DLinear(nn.Module):
    """DLinear (Zeng et al., 2023): decomposição por média móvel + duas camadas lineares
    por canal; as saídas dos canais são combinadas linearmente para prever o alvo."""
    def __init__(self, C, L, H, kernel=25, oc=None):
        super().__init__()
        self.k = kernel
        self.lin_t = nn.Linear(L, H)
        self.lin_s = nn.Linear(L, H)
        self.mix = nn.Linear(C, 1)

    def forward(self, x):                       # (B, L, C)
        xt = x.transpose(1, 2)                  # (B, C, L)
        pad = nn.functional.pad(xt, (self.k - 1, 0), mode="replicate")
        tend = nn.functional.avg_pool1d(pad, self.k, stride=1)   # média móvel causal
        saz = xt - tend
        y = self.lin_t(tend) + self.lin_s(saz)  # (B, C, H)
        return self.mix(y.transpose(1, 2)).squeeze(-1)


class PatchTST(nn.Module):
    """PatchTST simplificado (Nie et al., 2023): canais independentes, janela dividida em
    patches (16 h, passo 8), codificador Transformer compartilhado; a cabeça combina as
    representações de todos os canais para prever o alvo."""
    def __init__(self, C, L, H, oc=32, patch=16, passo=8, camadas=2, cabecas=4, drop=0.1):
        super().__init__()
        self.patch, self.passo = patch, passo
        n_p = (L - patch) // passo + 2
        self.n_p = n_p
        self.emb = nn.Linear(patch, oc)
        self.pos = nn.Parameter(torch.randn(1, n_p, oc) * 0.02)
        enc = nn.TransformerEncoderLayer(oc, cabecas, 2 * oc, drop, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, camadas)
        self.head = nn.Linear(C * n_p * oc, H)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                       # (B, L, C)
        B, L, C = x.shape
        z = x.transpose(1, 2)                   # (B, C, L)
        z = nn.functional.pad(z, (0, self.passo), mode="replicate")
        z = z.unfold(-1, self.patch, self.passo)            # (B, C, n_p, patch)
        z = self.emb(z.reshape(B * C, self.n_p, self.patch)) + self.pos
        z = self.enc(z).reshape(B, -1)
        return self.head(self.drop(z))


MODELOS_PROFUNDOS = {
    "CNN-1D": lambda C, L, H, **k: CNN1D(C, L, H, **k),
    "WaveNet": lambda C, L, H, **k: WaveNet(C, L, H, **k),
    "SimpleRNN": lambda C, L, H, **k: Recorrente(C, L, H, "RNN", **k),
    "LSTM": lambda C, L, H, **k: Recorrente(C, L, H, "LSTM", **k),
    "GRU": lambda C, L, H, **k: Recorrente(C, L, H, "GRU", **k),
    "CNN-GRU": lambda C, L, H, **k: CNNGRU(C, L, H, **k),
    "DLinear": lambda C, L, H, **k: DLinear(C, L, H, **k),
    "PatchTST": lambda C, L, H, **k: PatchTST(C, L, H, **k),
}


def contar_parametros(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def treinar_profundo(nome, Xtr, ytr, Xva, yva, cfg: Config, oc=64, lr=1e-3, seed=42, verbose=False):
    fixar_semente(seed)
    torch.set_num_threads(cfg.threads)
    C, L, H = Xtr.shape[2], Xtr.shape[1], ytr.shape[1]
    kw = {} if nome == "DLinear" else {"oc": oc}
    m = MODELOS_PROFUNDOS[nome](C, L, H, **kw)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
    g = torch.Generator().manual_seed(seed)
    hist = {"treino": [], "val": []}
    melhor, estado, sem_melhora = np.inf, None, 0
    t0 = time.time()
    for ep in range(cfg.epocas):
        m.train()
        perm = torch.randperm(len(Xt), generator=g)
        soma = 0.0
        for i in range(0, len(Xt), cfg.batch):
            j = perm[i:i + cfg.batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(m(Xt[j]), yt[j])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            soma += loss.item() * len(j)
        m.eval()
        with torch.no_grad():
            lv = sum(nn.functional.mse_loss(m(Xv[i:i + 1024]), yv[i:i + 1024], reduction="sum").item()
                     for i in range(0, len(Xv), 1024)) / yv.numel()
        hist["treino"].append(soma / len(Xt))
        hist["val"].append(lv)
        sched.step(lv)
        if lv < melhor - 1e-5:
            melhor, sem_melhora = lv, 0
            estado = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            sem_melhora += 1
        if verbose:
            print(f"  ep {ep:3d} treino {hist['treino'][-1]:.4f} val {lv:.4f}")
        if sem_melhora >= cfg.paciencia:
            break
    m.load_state_dict(estado)
    m.eval()
    return m, {"oc": oc, "lr": lr}, {"val_mse": melhor, "hist": hist, "epocas": len(hist["val"]),
                                     "tempo_s": time.time() - t0, "params": contar_parametros(m)}


def prever_profundo(m, X):
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(X[i:i + 2048])).numpy() for i in range(0, len(X), 2048)])
