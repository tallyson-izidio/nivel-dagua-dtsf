"""Caracterização temporal das séries-alvo (somente partição de treino)."""
import sys, os, json
import numpy as np, pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tsa.seasonal import STL
sys.path.insert(0, os.path.dirname(__file__))
import dtsf
import warnings; warnings.filterwarnings("ignore")
series, info_csv, saida = sys.argv[1], sys.argv[2], sys.argv[3]
alvos = sys.argv[4:]
cfg = dtsf.Config()
df, info = dtsf.carregar(series, info_csv)
info = info.set_index("codigo")
linhas = []
for a in alvos:
    al, vz, pv = dtsf.colunas_do_alvo(df, info.loc[a].to_dict() | {"codigo": a}, cfg)
    b = dtsf.preparar(df, al, vz, pv, cfg)
    y = pd.Series(b.y, index=b.tempos)
    tr = y[:pd.Timestamp(cfg.inicio_val) - pd.Timedelta(hours=1)]
    tri = tr.interpolate(limit_direction="both")
    adf_n = adfuller(tri.values, maxlag=48, autolag=None)[1]
    adf_d = adfuller(tri.diff().dropna().values, maxlag=48, autolag=None)[1]
    kp_n = kpss(tri.values, nlags=48)[1]
    ac = acf(tri.values, nlags=168, fft=True)
    acd = acf(tri.diff().dropna().values, nlags=48, fft=True)
    st = STL(tri.values, period=24, robust=True).fit()
    fs = max(0, 1 - np.var(st.resid) / np.var(st.seasonal + st.resid))
    ft = max(0, 1 - np.var(st.resid) / np.var(st.trend + st.resid))
    # defasagem de máxima correlação cruzada (dif.) com cada vizinha, 0..48 h
    lag = {}
    for v in vz:
        x = df[v][:tr.index[-1]].interpolate(limit=6).diff()
        yy = tr.diff()
        cc = [yy.corr(x.shift(k)) for k in range(0, 49)]
        lag[v] = (int(np.nanargmax(cc)), round(float(np.nanmax(cc)), 2))
    rain = df[pv][:tr.index[-1]].mean(axis=1)
    ccr = [tr.diff().corr(rain.shift(k)) for k in range(0, 73)]
    linhas.append({"estacao": a, "n_treino_h": int(tr.notna().sum()), "falt_treino_%": round(100 * tr.isna().mean(), 2),
                   "media_cm": round(tr.mean(), 1), "dp_cm": round(tr.std(), 1), "amplitude_cm": round(tr.max() - tr.min(), 1),
                   "ADF_p_nivel": adf_n, "ADF_p_dif": adf_d, "KPSS_p_nivel": kp_n,
                   "acf1": round(ac[1], 4), "acf24": round(ac[24], 3), "acf168": round(ac[168], 3), "acf24_dif": round(acd[24], 3),
                   "forca_sazonal_24h": round(fs, 3), "forca_tendencia": round(ft, 3),
                   "lag_viz_h(corr)": json.dumps(lag), "lag_chuva_h": int(np.nanargmax(ccr)), "corr_chuva": round(float(np.nanmax(ccr)), 3)})
pd.DataFrame(linhas).to_csv(os.path.join(saida, "caracterizacao.csv"), index=False)
print(pd.DataFrame(linhas).T.to_string())
