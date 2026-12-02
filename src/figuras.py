"""Gera tabelas e figuras do artigo a partir de resultados/. Uso:
    python src/figuras.py --series ... --info ... --res resultados --fig figuras"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dtsf  # noqa: E402
from dtsf import carregar, colunas_do_alvo, preparar, verdade, dm_teste  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 200, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})

ORDEM = ["Persistência", "Persist. sazonal (24 h)", "Árvore de Decisão", "XGBoost", "CNN-1D", "WaveNet",
         "SimpleRNN", "LSTM", "GRU", "CNN-GRU", "DLinear", "PatchTST"]
CORES = dict(zip(ORDEM, ["#000000", "#7f7f7f", "#8c564b", "#d62728", "#1f77b4", "#17becf",
                         "#bcbd22", "#2ca02c", "#9467bd", "#ff7f0e", "#e377c2", "#393b79"]))
VAR_NOME = {"bruto": "Bruto", "stl": "STL", "wavelet": "Wavelet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--res", default="resultados")
    ap.add_argument("--fig", default="figuras")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    met = pd.read_csv(os.path.join(a.res, "metricas.csv"), dtype={"estacao": str})
    hor = pd.read_csv(os.path.join(a.res, "mae_por_horizonte.csv"), dtype={"estacao": str})
    hist = json.load(open(os.path.join(a.res, "historicos.json")))
    estacoes = list(dict.fromkeys(met.estacao))
    principal = estacoes[0]

    # ---------------- Tabela geral (média nas estações) ----------------
    base = met[met.variante == "-"]
    mod = met[met.variante != "-"]
    agg = mod.groupby(["modelo", "variante"])[["MAE", "RMSE", "MASE", "DTW", "MAE_h1", "MAE_h24", "MAE_cheia"]].mean()
    tab = []
    for m in ORDEM:
        if m in base.modelo.values:
            r = base[base.modelo == m][["MAE", "RMSE", "MASE", "DTW", "MAE_h1", "MAE_h24", "MAE_cheia"]].mean()
            tab.append({"modelo": m, "variante": "-", **r.to_dict()})
        elif m in agg.index.get_level_values(0):
            sub = agg.loc[m]
            vb = sub.loc["bruto"].to_dict()
            vbest = sub["MAE"].idxmin()
            tab.append({"modelo": m, "variante": "bruto", **vb})
            tab.append({"modelo": m, "variante": f"melhor ({vbest})", **sub.loc[vbest].to_dict()})
    tab = pd.DataFrame(tab)
    p = base[base.modelo == "Persistência"].MAE.mean()
    tab["ganho_vs_persist_%"] = 100 * (1 - tab.MAE / p)
    tab.to_csv(os.path.join(a.res, "tabela_geral.csv"), index=False)

    # por estação (bruto)
    pe = met[(met.variante.isin(["-", "bruto"]))].pivot_table(index="modelo", columns="estacao", values="MAE")
    pe = pe.reindex([m for m in ORDEM if m in pe.index])
    pe.to_csv(os.path.join(a.res, "tabela_mae_por_estacao.csv"))

    # ---------------- Ablação ----------------
    ab = mod.pivot_table(index="modelo", columns="variante", values="MAE", aggfunc="mean")
    ab = ab.reindex([m for m in ORDEM if m in ab.index])[["bruto", "stl", "wavelet"]]
    for v in ["stl", "wavelet"]:
        ab[f"Δ{v}_%"] = 100 * (ab[v] / ab["bruto"] - 1)
    # consistência: em quantas estações a variante melhora
    for v in ["stl", "wavelet"]:
        piv = mod.pivot_table(index=["modelo", "estacao"], columns="variante", values="MAE")
        ab[f"melhora_{v}_n"] = (piv[v] < piv["bruto"]).groupby(level=0).sum().reindex(ab.index)
    ab.to_csv(os.path.join(a.res, "tabela_ablacao.csv"))
    abr = mod.pivot_table(index="modelo", columns="variante", values="RMSE", aggfunc="mean")
    abr = abr.reindex([m for m in ORDEM if m in abr.index])[["bruto", "stl", "wavelet"]]
    abr.to_csv(os.path.join(a.res, "tabela_ablacao_rmse.csv"))
    abc = mod.pivot_table(index="modelo", columns="variante", values="MAE_cheia", aggfunc="mean")
    abc = abc.reindex([m for m in ORDEM if m in abc.index])[["bruto", "stl", "wavelet"]]
    abc.to_csv(os.path.join(a.res, "tabela_ablacao_cheia.csv"))

    # ---------------- Diebold-Mariano: cada modelo (bruto) vs persistência, h=24 ----------------
    dm = []
    for est in estacoes:
        ep = np.load(os.path.join(a.res, f"erros_{est}_persistencia.npy"))
        for m in ORDEM[2:]:
            for v in ["bruto", "stl", "wavelet"]:
                f = os.path.join(a.res, f"erros_{est}_{v}_{m}.npy")
                if not os.path.exists(f):
                    continue
                em = np.load(f)
                for h in (1, 6, 24):
                    s, pv = dm_teste(em[:, h - 1], ep[:, h - 1], h=h)
                    dm.append({"estacao": est, "modelo": m, "variante": v, "h": h, "DM": s, "p": pv})
    dm = pd.DataFrame(dm)
    dm.to_csv(os.path.join(a.res, "diebold_mariano.csv"), index=False)
    # DM de cada variante vs bruto (mesmo modelo)
    dmv = []
    for est in estacoes:
        for m in ORDEM[2:]:
            fb = os.path.join(a.res, f"erros_{est}_bruto_{m}.npy")
            if not os.path.exists(fb):
                continue
            eb = np.load(fb)
            for v in ["stl", "wavelet"]:
                ev = np.load(os.path.join(a.res, f"erros_{est}_{v}_{m}.npy"))
                s, pv = dm_teste(np.abs(ev).mean(1), np.abs(eb).mean(1), h=24)
                dmv.append({"estacao": est, "modelo": m, "variante": v, "DM": s, "p": pv})
    pd.DataFrame(dmv).to_csv(os.path.join(a.res, "dm_variante_vs_bruto.csv"), index=False)

    # ---------------- Fig 1: série principal com partições ----------------
    df, info = carregar(a.series, a.info)
    cfg = dtsf.Config()
    rd = pd.read_csv(os.path.join(a.res, "resumo_dados.csv"), dtype={"estacao": str}).set_index("estacao")
    fig, axs = plt.subplots(len(estacoes), 1, figsize=(3.5, 0.95 * len(estacoes) + 0.3), sharex=True)
    axs = np.atleast_1d(axs)
    blocos = {}
    for est in estacoes:
        al, vz, pv = colunas_do_alvo(df, info.set_index("codigo").loc[est].to_dict() | {"codigo": est}, cfg)
        blocos[est] = preparar(df, al, vz, pv, cfg)
    for ax, est in zip(axs, estacoes):
        s = pd.Series(blocos[est].y, index=blocos[est].tempos) / 100.0
        ax.plot(s.index, s.values, lw=0.5, color="#1f4e79")
        ax.axvspan(pd.Timestamp(cfg.inicio_val), pd.Timestamp(cfg.inicio_teste), color="#f4b183", alpha=0.35, lw=0)
        ax.axvspan(pd.Timestamp(cfg.inicio_teste), s.index[-1], color="#a9d18e", alpha=0.35, lw=0)
        ax.set_ylabel(f"{est}\n(m)", fontsize=6.5)
        ax.tick_params(labelsize=6)
        pl = str(rd.loc[est, "pluviometros"]) if est in rd.index else ""
        pl = [x for x in pl.split(";") if x and x in df.columns]
        if pl:
            ax2 = ax.twinx()
            ax2.bar(df.loc[:cfg.fim].index, df.loc[:cfg.fim, pl].mean(axis=1), width=0.05, color="#5b9bd5", alpha=0.6)
            ax2.set_ylim(df.loc[:cfg.fim, pl].mean(axis=1).max() * 3, 0)
            ax2.set_ylabel("chuva\n(mm/h)", fontsize=5.5)
            ax2.tick_params(labelsize=5.5)
            ax2.spines["top"].set_visible(False)
    axs[0].text(pd.Timestamp("2022-08-01"), axs[0].get_ylim()[1], "treino", va="top", fontsize=7)
    axs[0].text(pd.Timestamp(cfg.inicio_val), axs[0].get_ylim()[1], " val.", va="top", fontsize=7)
    axs[0].text(pd.Timestamp(cfg.inicio_teste), axs[0].get_ylim()[1], " teste", va="top", fontsize=7)
    axs[-1].xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    axs[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%y"))
    fig.savefig(os.path.join(a.fig, "fig1_series.png"))
    plt.close(fig)

    # ---------------- Fig 2: curvas de aprendizado (estação principal, bruto) ----------------
    prof = [m for m in ORDEM[4:] if f"{principal}|bruto|{m}" in hist]
    nc = 4
    nr = int(np.ceil(len(prof) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.5, 1.05 * nr + 0.2), sharey=True)
    for ax, m in zip(axs.flat, prof):
        h = hist[f"{principal}|bruto|{m}"]
        ax.plot(np.arange(1, len(h["treino"]) + 1), h["treino"], label="treino", color="#1f77b4", lw=1)
        ax.plot(np.arange(1, len(h["val"]) + 1), h["val"], label="validação", color="#d62728", lw=1)
        ax.axvline(int(np.argmin(h["val"])) + 1, color="gray", ls=":", lw=0.8)
        ax.set_title(m, fontsize=6.5, pad=2)
        ax.set_ylim(0, 2.0)
        ax.tick_params(labelsize=5.5)
    for ax in axs.flat[len(prof):]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("época", fontsize=6)
    for ax in axs[:, 0]:
        ax.set_ylabel("MSE", fontsize=6)
    axs.flat[0].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.4)
    fig.savefig(os.path.join(a.fig, "fig2_aprendizado.png"))
    plt.close(fig)

    # ---------------- Fig 3: MAE por horizonte (média das estações) ----------------
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    for ax, var in zip(axs, ["bruto", "melhor"]):
        for m in ORDEM:
            if m in base.modelo.values:
                d = hor[(hor.modelo == m)].groupby("h").MAE.mean()
                ls = "--"
            else:
                if var == "bruto":
                    d = hor[(hor.modelo == m) & (hor.variante == "bruto")]
                else:
                    vb = mod[mod.modelo == m].groupby("variante").MAE.mean().idxmin() if m in mod.modelo.values else None
                    d = hor[(hor.modelo == m) & (hor.variante == vb)]
                if d.empty:
                    continue
                d = d.groupby("h").MAE.mean()
                ls = "-"
            ax.plot(d.index, d.values, ls, color=CORES[m], lw=1.1 if ls == "-" else 1.3, label=m)
        ax.set_xlabel("passo à frente h (horas)")
        ax.set_title("Entrada bruta" if var == "bruto" else "Melhor pré-processamento por modelo")
        ax.set_xticks([1, 6, 12, 18, 24])
    axs[0].set_ylabel("MAE (cm, média das 3 estações)")
    hs, ls_ = axs[0].get_legend_handles_labels()
    fig.legend(hs, ls_, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "fig3_horizonte.png"))
    plt.close(fig)

    # ---------------- Fig 4: hidrograma da cheia ----------------
    def n_cheia(est):
        b = blocos[est]
        o = b.tempos[b.idx["teste"]]
        return int(((o >= pd.Timestamp(cfg.cheia_ini)) & (o <= pd.Timestamp(cfg.cheia_fim))).sum())
    est4 = "74100000" if "74100000" in estacoes else max(estacoes, key=n_cheia)
    b4 = blocos[est4]
    vt = verdade(b4, "teste", cfg.H)
    orig = b4.tempos[b4.idx["teste"]]
    m4 = mod[mod.estacao == est4].sort_values("MAE").iloc[0]
    mm, vv = m4.modelo, m4.variante
    pred = np.load(os.path.join(a.res, f"erros_{est4}_{vv}_{mm}.npy")) + vt
    pers = np.load(os.path.join(a.res, f"erros_{est4}_persistencia.npy")) + vt
    obs = pd.Series(b4.y, index=b4.tempos)["2024-04-27":"2024-05-12"] / 100
    idx_h = pd.date_range(obs.index[0], obs.index[-1], freq="h")
    fig, ax = plt.subplots(figsize=(3.5, 1.75))
    ax.plot(obs.index, obs.values, color="k", lw=1.4, label="observado")
    for h, ls, cor in ((6, "-", CORES.get(mm, "r")), (24, "-", "#8c2d04")):
        tt = orig + pd.Timedelta(hours=h)
        sm = pd.Series(pred[:, h - 1] / 100, index=tt).reindex(idx_h)
        ax.plot(sm.index, sm.values, ls, color=cor, lw=1.0, label=f"{mm}, {h} h antes")
    tt = orig + pd.Timedelta(hours=24)
    sp = pd.Series(pers[:, 23] / 100, index=tt).reindex(idx_h)
    ax.plot(sp.index, sp.values, color="#7f7f7f", lw=0.9, ls="--", label="persistência, 24 h antes")
    ax.set_ylabel("nível (m)", fontsize=7)
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[28, 1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
    ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(a.fig, "fig4_cheia.png"))
    plt.close(fig)
    with open(os.path.join(a.res, "fig4_info.txt"), "w") as f:
        f.write(f"{est4} {mm} {vv} origens_na_cheia={n_cheia(est4)}\n")

    # ---------------- Fig 5: ablação (barras Δ%) ----------------
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    mods = [m for m in ab.index]
    x = np.arange(len(mods))
    ax.bar(x - 0.2, ab["Δstl_%"], 0.4, label="STL", color="#4472c4")
    ax.bar(x + 0.2, ab["Δwavelet_%"], 0.4, label="Wavelet", color="#ed7d31")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(mods, rotation=55, ha="right")
    ax.set_ylabel("ΔMAE vs. bruto (%)\n(<0 = melhora)")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(a.fig, "fig5_ablacao.png"))
    plt.close(fig)
    print(tab.round(2).to_string())
    print(ab.round(2).to_string())


if __name__ == "__main__":
    main()
