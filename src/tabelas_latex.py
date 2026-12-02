"""Gera as tabelas LaTeX do artigo a partir de resultados/."""
import sys, numpy as np, pandas as pd
res = sys.argv[1] if len(sys.argv) > 1 else "resultados"
m = pd.read_csv(f"{res}/metricas.csv", dtype={"estacao": str})
ests = list(dict.fromkeys(m.estacao))
ORD = ["Persistência", "Persist. sazonal (24 h)", "Árvore de Decisão", "XGBoost", "CNN-1D", "WaveNet",
       "SimpleRNN", "LSTM", "GRU", "CNN-GRU", "DLinear", "PatchTST"]
NOME = {"Persist. sazonal (24 h)": "Persist. sazonal", "Árvore de Decisão": "Árv. de Decisão"}
b = m[m.variante.isin(["-", "bruto"])].set_index(["modelo", "estacao"])
def f(x, best): return ("\\textbf{%.1f}" % x) if abs(x - best) < 1e-9 else "%.1f" % x
L = []
best = {}
for e in ests:
    for k in ["MAE", "RMSE", "MAE_cheia"]:
        best[(e, k)] = b.xs(e, level=1)[k].min()
for c in ["MASE", "DTW"]:
    best[c] = b.groupby(level=0)[c].mean().min()
for mod in ORD:
    r = [NOME.get(mod, mod)]
    for e in ests:
        x = b.loc[(mod, e)]
        r += [f(x.MAE, best[(e, "MAE")]), f(x.RMSE, best[(e, "RMSE")]), f(x.MAE_cheia, best[(e, "MAE_cheia")])]
    g = b.loc[mod]
    r += [f(g.MASE.mean(), best["MASE"]).replace("%.1f" % g.MASE.mean(), "%.2f" % g.MASE.mean()) if False else ("\\textbf{%.2f}" % g.MASE.mean() if abs(g.MASE.mean()-best["MASE"])<1e-9 else "%.2f" % g.MASE.mean()),
          f(g.DTW.mean(), best["DTW"])]
    pr = g.parametros.mean() if "parametros" in g and g.parametros.notna().any() else np.nan
    t = g.tempo_s.mean() if g.tempo_s.notna().any() else np.nan
    r += ["--" if np.isnan(pr) else (f"{pr/1000:.0f}k" if pr >= 1000 else f"{pr:.0f}"), "--" if np.isnan(t) else f"{t:.0f}"]
    L.append(" & ".join(r) + " \\\\")
    if mod in ("Persist. sazonal (24 h)", "XGBoost", "CNN-GRU"):
        L.append("\\midrule")
open(f"{res}/tab_geral.tex", "w").write("\n".join(L))
# ablação
v = m[m.variante != "-"]
ab = v.pivot_table(index="modelo", columns="variante", values="MAE", aggfunc="mean")
abc = v.pivot_table(index="modelo", columns="variante", values="MAE_cheia", aggfunc="mean")
piv = v.pivot_table(index=["modelo", "estacao"], columns="variante", values="MAE")
dv = pd.read_csv(f"{res}/dm_variante_vs_bruto.csv", dtype={"estacao": str})
L = []
tot = {"stl": [0, 0, 0], "wavelet": [0, 0, 0]}
for mod in ORD[2:]:
    r = [NOME.get(mod, mod), "%.2f" % ab.loc[mod, "bruto"]]
    for var in ["stl", "wavelet"]:
        d = 100 * (ab.loc[mod, var] / ab.loc[mod, "bruto"] - 1)
        n = int((piv.loc[mod][var] < piv.loc[mod]["bruto"]).sum())
        sub = dv[(dv.modelo == mod) & (dv.variante == var)]
        sp = int(((sub.p < 0.05) & (sub.DM < 0)).sum()); sn = int(((sub.p < 0.05) & (sub.DM > 0)).sum())
        tot[var][0] += n; tot[var][1] += sp; tot[var][2] += sn
        ds = ("\\textbf{%+.1f}" % d) if d < 0 else "%+.1f" % d
        r += [ds, f"{n}/3", f"{sp}/{sn}"]
    L.append(" & ".join(r) + " \\\\")
L.append("\\midrule")
L.append(" & ".join(["Total", ""] + sum([["", f"{tot[v][0]}/30", f"{tot[v][1]}/{tot[v][2]}"] for v in ["stl", "wavelet"]], [])) + " \\\\")
open(f"{res}/tab_ablacao.tex", "w").write("\n".join(L))
print(open(f"{res}/tab_geral.tex").read()); print(open(f"{res}/tab_ablacao.tex").read())
# MAE cheia ablação
print(abc.round(2))
