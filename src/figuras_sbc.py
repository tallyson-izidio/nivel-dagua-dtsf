"""Figuras compactas para a versão SBC do artigo (horizonte + cheia; curvas de aprendizado)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from dtsf import Config, carregar, colunas_do_alvo, preparar, verdade  # noqa: E402
from figuras import ORDEM, CORES  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "figure.dpi": 220, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
series, info_csv, res, fig = sys.argv[1:5]
cfg = Config()
hor = pd.read_csv(f"{res}/mae_por_horizonte.csv", dtype={"estacao": str})
met = pd.read_csv(f"{res}/metricas.csv", dtype={"estacao": str})
hist = json.load(open(f"{res}/historicos.json"))

# ---- Figura A: (a) MAE x horizonte (bruto, média) ; (b) cheia no rio Uruguai
fig_, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.05, 1]})
for m in ORDEM:
    d = hor[(hor.modelo == m) & (hor.variante.isin(["-", "bruto"]))]
    if d.empty:
        continue
    d = d.groupby("h").MAE.mean()
    base = m.startswith("Persist")
    a1.plot(d.index, d.values, "--" if base else "-", color=CORES[m], lw=1.3 if base else 1.0, label=m.replace(" (24 h)", ""))
a1.set_xlabel("passo à frente h (horas)")
a1.set_ylabel("MAE (cm), média das 3 estações")
a1.set_xticks([1, 6, 12, 18, 24])
a1.set_title("(a) Erro ao longo do horizonte (entrada bruta)")
a1.legend(frameon=False, ncol=2, fontsize=5.8, loc="lower right", handlelength=1.6, columnspacing=0.8)
df, info = carregar(series, info_csv)
est = "74100000"
al, vz, pv = colunas_do_alvo(df, info.set_index("codigo").loc[est].to_dict() | {"codigo": est}, cfg)
b = preparar(df, al, vz, pv, cfg)
vt = verdade(b, "teste", cfg.H)
orig = b.tempos[b.idx["teste"]]
mm, vv = "DLinear", "bruto"
pred = np.load(f"{res}/erros_{est}_{vv}_{mm}.npy") + vt
pers = np.load(f"{res}/erros_{est}_persistencia.npy") + vt
obs = pd.Series(b.y, index=b.tempos)["2024-04-27":"2024-05-12"] / 100
idx_h = pd.date_range(obs.index[0], obs.index[-1], freq="h")
a2.plot(obs.index, obs.values, color="k", lw=1.5, label="observado")
for h, cor in ((6, CORES[mm]), (24, "#8c2d04")):
    s = pd.Series(pred[:, h - 1] / 100, index=orig + pd.Timedelta(hours=h)).reindex(idx_h)
    a2.plot(s.index, s.values, color=cor, lw=1.0, label=f"{mm}, emitida {h} h antes")
s = pd.Series(pers[:, 23] / 100, index=orig + pd.Timedelta(hours=24)).reindex(idx_h)
a2.plot(s.index, s.values, color="#7f7f7f", lw=0.9, ls="--", label="persistência, 24 h antes")
a2.set_ylabel("nível (m)")
a2.set_title("(b) Cheia de maio/2024, rio Uruguai (74100000)")
a2.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[28, 1, 4, 7, 10]))
a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
a2.legend(frameon=False, fontsize=6.3, loc="upper right")
fig_.tight_layout(w_pad=1.5)
fig_.savefig(os.path.join(fig, "sbc_fig1_horizonte_cheia.png"))
plt.close(fig_)

# ---- Figura B: curvas de aprendizado (86125500, bruto)
prof = [m for m in ORDEM[4:] if f"86125500|bruto|{m}" in hist]
fig_, axs = plt.subplots(2, 4, figsize=(7.2, 3.0), sharey=True)
for ax, m in zip(axs.flat, prof):
    h = hist[f"86125500|bruto|{m}"]
    ax.plot(np.arange(1, len(h["treino"]) + 1), h["treino"], color="#1f77b4", lw=1, label="treino")
    ax.plot(np.arange(1, len(h["val"]) + 1), h["val"], color="#d62728", lw=1, label="validação")
    ax.axvline(int(np.argmin(h["val"])) + 1, color="gray", ls=":", lw=0.8)
    ax.set_title(m, pad=2)
    ax.set_ylim(0, 2.0)
for ax in axs[-1]:
    ax.set_xlabel("época")
for ax in axs[:, 0]:
    ax.set_ylabel("MSE")
axs.flat[0].legend(frameon=False, fontsize=6.3)
fig_.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.5)
fig_.savefig(os.path.join(fig, "sbc_fig2_aprendizado.png"))
plt.close(fig_)
print("ok")

# ---- Figura 0: séries limpas + chuva (largura total)
fig_, axs = plt.subplots(3, 1, figsize=(7.2, 3.6), sharex=True)
info_i = info.set_index("codigo")
nomes = {"86125500": "86125500 – rio da Prata (PCH)", "74100000": "74100000 – rio Uruguai (Iraí)", "72810000": "72810000 – rio do Peixe (Tangará)"}
for ax, e in zip(axs, ["86125500", "74100000", "72810000"]):
    al, vz, pv = colunas_do_alvo(df, info_i.loc[e].to_dict() | {"codigo": e}, cfg)
    bb = preparar(df, al, vz, pv, cfg)
    s = pd.Series(bb.y, index=bb.tempos) / 100
    ax.plot(s.index, s.values, lw=0.5, color="#1f4e79")
    ax.axvspan(pd.Timestamp(cfg.inicio_val), pd.Timestamp(cfg.inicio_teste), color="#f4b183", alpha=0.35, lw=0)
    ax.axvspan(pd.Timestamp(cfg.inicio_teste), s.index[-1], color="#a9d18e", alpha=0.35, lw=0)
    ax.set_ylabel("nível (m)", fontsize=7)
    ax.set_title(nomes[e], fontsize=7.5, loc="left", pad=2)
    chuva = df.loc[:cfg.fim, pv].mean(axis=1)
    ax2 = ax.twinx()
    ax2.bar(chuva.index, chuva.values, width=0.05, color="#5b9bd5", alpha=0.6)
    ax2.set_ylim(chuva.max() * 3, 0)
    ax2.set_ylabel("chuva (mm/h)", fontsize=6)
    ax2.tick_params(labelsize=6)
    ax2.spines["top"].set_visible(False)
axs[0].text(pd.Timestamp("2023-02-01"), axs[0].get_ylim()[0], "treino", fontsize=7, va="bottom")
axs[0].text(pd.Timestamp("2024-01-10"), axs[0].get_ylim()[0], "valid.", fontsize=7, va="bottom")
axs[0].text(pd.Timestamp("2024-05-20"), axs[0].get_ylim()[0], "teste", fontsize=7, va="bottom")
fig_.tight_layout(pad=0.3, h_pad=0.4)
fig_.savefig(os.path.join(fig, "sbc_fig0_series.png"))
plt.close(fig_)
print("ok0")
