"""Executa todos os experimentos. Uso:
    python src/executar.py --series dados/series_nivel_horario.csv --info dados/estacoes_info.csv \
        --alvos 86125500 86405000 87230000 --saida resultados
É retomável: linhas já gravadas em metricas.csv não são refeitas."""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dtsf  # noqa: E402

TABULARES = ["Árvore de Decisão", "XGBoost"]
PROFUNDOS = ["CNN-1D", "WaveNet", "SimpleRNN", "LSTM", "GRU", "CNN-GRU"]
BONUS = ["DLinear", "PatchTST"]
VARIANTES = ["bruto", "stl", "wavelet"]

COLUNAS = ["estacao", "variante", "modelo", "MAE", "RMSE", "MASE", "DTW", "MAE_h1", "MAE_h24", "MAE_cheia",
           "RMSE_cheia", "MAE_resto", "val_mse", "tempo_s", "parametros", "C_entrada", "epocas"]
GRADE_ARVORE = {"max_depth": [6, 10, 16, None], "min_samples_leaf": [5, 20, 80]}
GRADE_XGB = {"max_depth": [4, 6], "learning_rate": [0.03, 0.1]}
GRADE_PROF = [(32, 1e-3), (64, 1e-3), (64, 3e-3)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--alvos", nargs="+", required=True)
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--rapido", action="store_true", help="teste de fumaça")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    cfg = dtsf.Config()
    cfg.threads = args.threads
    if args.rapido:
        cfg.epocas, cfg.paciencia = 2, 1
    os.makedirs(args.saida, exist_ok=True)
    df, info = dtsf.carregar(args.series, args.info)
    info = info.set_index("codigo")

    arq_met = os.path.join(args.saida, "metricas.csv")
    arq_hor = os.path.join(args.saida, "mae_por_horizonte.csv")
    arq_hist = os.path.join(args.saida, "historicos.json")
    arq_hp = os.path.join(args.saida, "hiperparametros.json")
    feitos = set()
    if os.path.exists(arq_met):
        m0 = pd.read_csv(arq_met, dtype={"estacao": str})
        feitos = set(zip(m0.estacao, m0.variante, m0.modelo))
    historicos = json.load(open(arq_hist)) if os.path.exists(arq_hist) else {}
    hps = json.load(open(arq_hp)) if os.path.exists(arq_hp) else {}

    def gravar(est, var, mod, met, mae_h, extra):
        linha = {"estacao": est, "variante": var, "modelo": mod, **met, **extra}
        pd.DataFrame([linha]).reindex(columns=COLUNAS).to_csv(arq_met, mode="a", header=not os.path.exists(arq_met), index=False)
        hor = pd.DataFrame({"estacao": est, "variante": var, "modelo": mod,
                            "h": np.arange(1, len(mae_h) + 1), "MAE": mae_h})
        hor.to_csv(arq_hor, mode="a", header=not os.path.exists(arq_hor), index=False)
        feitos.add((est, var, mod))

    resumo_dados = []
    for k, alvo in enumerate(args.alvos):
        alvo, viz, pluv = dtsf.colunas_do_alvo(df, info.loc[alvo].rename(None).to_dict() | {"codigo": alvo}, cfg)
        b = dtsf.preparar(df, alvo, viz, pluv, cfg)
        log(f"[{alvo}] viz={viz} pluv={pluv} janelas:",
            {p: len(v) for p, v in b.idx.items()}, "leituras espúrias removidas:", b.removidos)
        resumo_dados.append({"estacao": alvo, "vizinhas": ";".join(viz), "pluviometros": ";".join(pluv),
                             **{f"n_{p}": len(v) for p, v in b.idx.items()},
                             "mase_escala_cm": b.mase_escala,
                             "espurias_removidas": json.dumps(b.removidos)})
        yv_true = dtsf.verdade(b, "teste", cfg.H)
        t_or = b.tempos[b.idx["teste"]]
        ytr, yva = dtsf.alvo_escalonado(b, "treino", cfg.H), dtsf.alvo_escalonado(b, "val", cfg.H)

        # baselines
        for nome, f in [("Persistência", dtsf.persistencia), ("Persist. sazonal (24 h)", dtsf.persistencia_sazonal)]:
            if (alvo, "-", nome) in feitos:
                continue
            p = f(b, "teste", cfg.H)
            met = dtsf.metricas(yv_true, p, b.mase_escala, t_or, cfg)
            gravar(alvo, "-", nome, met, np.abs(p - yv_true).mean(0), {})
            if nome == "Persistência":
                np.save(os.path.join(args.saida, f"erros_{alvo}_persistencia.npy"), (p - yv_true).astype(np.float32))

        cache = {}
        for var in VARIANTES:
            Xtr = dtsf.construir_entrada(b, "treino", var, cfg, cache)
            Xva = dtsf.construir_entrada(b, "val", var, cfg, cache)
            Xte = dtsf.construir_entrada(b, "teste", var, cfg, cache)
            for mod in TABULARES + PROFUNDOS + BONUS:
                if (alvo, var, mod) in feitos:
                    continue
                t0 = time.time()
                chave_hp = mod
                if mod in TABULARES:
                    Ftr, Fva, Fte = dtsf.achatar(Xtr), dtsf.achatar(Xva), dtsf.achatar(Xte)
                    if chave_hp in hps:          # hiperparâmetros escolhidos no 1º alvo / bruto
                        g = {kk: [vv] for kk, vv in hps[chave_hp].items() if kk in ("max_depth", "min_samples_leaf", "learning_rate")}
                    else:
                        g = GRADE_ARVORE if mod == "Árvore de Decisão" else GRADE_XGB
                    if mod == "Árvore de Decisão":
                        m, hp, inf = dtsf.treinar_arvore(Ftr, ytr, Fva, yva, g, cfg.seed)
                    else:
                        m, hp, inf = dtsf.treinar_xgb(Ftr, ytr, Fva, yva, g, cfg.seed, cfg.threads)
                    pe = m.predict(Fte)
                    params = int(m.tree_.node_count) if mod == "Árvore de Decisão" else int(hp.get("n_arvores", 0))
                else:
                    if chave_hp in hps:
                        grade = [(hps[chave_hp]["oc"], hps[chave_hp]["lr"])]
                    else:
                        grade = GRADE_PROF if mod != "DLinear" else [(0, 1e-3), (0, 3e-3)]
                    melhor = None
                    for oc, lr in grade:
                        m, hp, inf = dtsf.treinar_profundo(mod, Xtr, ytr, Xva, yva, cfg, oc=oc, lr=lr, seed=cfg.seed)
                        log(f"   {alvo} {var} {mod} oc={oc} lr={lr}: val {inf['val_mse']:.4f} ({inf['epocas']} ép, {inf['tempo_s']:.0f}s)")
                        if melhor is None or inf["val_mse"] < melhor[2]["val_mse"]:
                            melhor = (m, hp, inf)
                    m, hp, inf = melhor
                    pe = dtsf.prever_profundo(m, Xte)
                    params = inf["params"]
                if chave_hp not in hps:
                    hps[chave_hp] = hp
                    json.dump(hps, open(arq_hp, "w"), indent=1, default=str)
                p = dtsf.para_nivel(b, "teste", pe)
                met = dtsf.metricas(yv_true, p, b.mase_escala, t_or, cfg)
                extra = {"val_mse": inf["val_mse"], "tempo_s": round(time.time() - t0, 1), "parametros": params,
                         "C_entrada": Xtr.shape[2], "epocas": inf.get("epocas", np.nan)}
                gravar(alvo, var, mod, met, np.abs(p - yv_true).mean(0), extra)
                if "hist" in inf:
                    historicos[f"{alvo}|{var}|{mod}"] = inf["hist"]
                    json.dump(historicos, open(arq_hist, "w"))
                np.save(os.path.join(args.saida, f"erros_{alvo}_{var}_{mod}.npy"), (p - yv_true).astype(np.float32))
                if k == 0:
                    np.save(os.path.join(args.saida, f"pred_{alvo}_{var}_{mod}.npy"), p.astype(np.float32))
                log(f"[{alvo}] {var:8s} {mod:18s} MAE {met['MAE']:.2f} RMSE {met['RMSE']:.2f} "
                    f"MASE {met['MASE']:.3f} ({time.time() - t0:.0f}s)")
        if k == 0:
            np.save(os.path.join(args.saida, f"verdade_{alvo}.npy"), yv_true.astype(np.float32))
            pd.Series(t_or.astype(str)).to_csv(os.path.join(args.saida, f"origens_{alvo}.csv"), index=False)
    pd.DataFrame(resumo_dados).to_csv(os.path.join(args.saida, "resumo_dados.csv"), index=False)
    log("fim")


if __name__ == "__main__":
    main()
