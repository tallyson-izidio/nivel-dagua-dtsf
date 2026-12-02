# Artigo (template SBC)

**Previsão do nível d’água em rios do Rio Grande do Sul com redes neurais: o pré-processamento ajuda?**
Tállyson Emanoel Roques Izidio — Programa de Pós-Graduação em Ciência da Computação, UERN/UFERSA, Mossoró/RN.

| Arquivo | O que é |
|---|---|
| `artigo_sbc_final.pdf` | Versão final em PDF (LaTeX, template SBC) |
| `artigo_sbc.docx` | Mesma versão em Word (abre no Word e no Google Docs), formatação SBC |
| `artigo_sbc_final.tex` | Fonte LaTeX completa (compilar com `pdflatex` + `bibtex`) |
| `artigo_sbc.tex` + `montar.py` | Modelo do texto; `montar.py` insere tabelas, autor e link e gera `artigo_sbc_final.tex` |
| `referencias.bib`, `sbc-template.sty`, `sbc.bst` | Referências e arquivos do template SBC |
| `sbc_fig*.png` | Figuras do artigo |
| `gerar_docx.js` | Script que gera o `.docx` (`node gerar_docx.js artigo_sbc.docx`) |

Compilar o PDF:
```bash
python3 montar.py && pdflatex artigo_sbc_final && bibtex artigo_sbc_final && pdflatex artigo_sbc_final && pdflatex artigo_sbc_final
```
