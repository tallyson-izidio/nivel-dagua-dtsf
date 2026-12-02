import re, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
autor = sys.argv[1] if len(sys.argv) > 1 else "Tállyson Emanoel Roques Izidio\\inst{1}"
afil = sys.argv[2] if len(sys.argv) > 2 else "Programa de Pós-Graduação em Ciência da Computação\\\\Universidade do Estado do Rio Grande do Norte (UERN) e\\\\Universidade Federal Rural do Semi-Árido (UFERSA)\\\\Av. Francisco Mota, s/n -- Bairro Costa e Silva -- Mossoró/RN -- Brasil"
repo = sys.argv[3] if len(sys.argv) > 3 else "https://github.com/tallyson-izidio/nivel-dagua-dtsf"
def com(s): return re.sub(r'(\d)\.(\d)', r'\1{,}\2', s)
tg = open('../resultados/tab_geral_sbc.tex').read()
ta = re.sub(r'(?<![A-Za-z])([-+])(?=\d)', r'$\1$', com(open('../resultados/tab_ablacao.tex').read()))
t = open('artigo_sbc.tex').read()
t = t.replace("%%TABGERAL%%", tg).replace("%%TABABL%%", ta).replace("%%AUTOR%%", autor).replace("%%AFILIACAO%%", afil).replace("%%REPO%%", repo)
open('artigo_sbc_final.tex', 'w').write(t)
