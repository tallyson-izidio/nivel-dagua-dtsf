// Gera o artigo no formato SBC (Word), com o mesmo conteúdo do PDF.
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, WidthType, BorderStyle, ShadingType, LineRuleType, ExternalHyperlink,
} = require("docx");

const FIG = __dirname + "/";
const cm = (x) => Math.round(x * 567); // twips
const PT = (x) => x * 2;               // half-points
const TIMES = "Times New Roman";
const HELV = "Arial";

// ---------- inline: **negrito**, *itálico* ----------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), ...base, bold: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), ...base, italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

let primeiroDaSecao = true;
function P(text, opts = {}) {
  const indent = primeiroDaSecao || opts.noIndent ? undefined : { firstLine: cm(1.27) };
  primeiroDaSecao = false;
  return new Paragraph({
    children: runs(text),
    alignment: AlignmentType.JUSTIFIED,
    spacing: { before: 120, after: 0, line: 240, lineRule: LineRuleType.AUTO },
    indent,
  });
}
function H(text) {
  primeiroDaSecao = true;
  return new Paragraph({
    children: [new TextRun({ text, bold: true, size: PT(13), font: TIMES })],
    spacing: { before: 240, after: 0 }, keepNext: true,
  });
}
function bullet(text) {
  return new Paragraph({
    children: runs(text), alignment: AlignmentType.JUSTIFIED,
    spacing: { before: 60, after: 0 }, indent: { left: cm(1.27), hanging: cm(0.5) },
  });
}
function captionFig(text) {
  return new Paragraph({
    children: runs(text, { font: HELV, size: PT(10), bold: true }),
    alignment: AlignmentType.JUSTIFIED,
    spacing: { before: 120, after: 120 }, indent: { left: cm(0.8), right: cm(0.8) },
  });
}
function figure(file, widthCm) {
  const [w, h] = { "sbc_fig0_series.png": [1613, 821], "sbc_fig1_horizonte_cheia.png": [1575, 541], "sbc_fig2_aprendizado.png": [1613, 689] }[file];
  const wpx = widthCm * 37.8, hpx = wpx * h / w;
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG + file), transformation: { width: Math.round(wpx), height: Math.round(hpx) },
      altText: { title: file, description: file, name: file } })],
  });
}

// ---------- tabelas: estilo SBC (só linhas horizontais) ----------
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const LINE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
function table(rows, widthsCm, { fontPt = 9, boldCells = [], midrules = [] } = {}) {
  const tw = widthsCm.map(cm);
  const n = rows.length;
  return new Table({
    alignment: AlignmentType.CENTER,
    width: { size: tw.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    columnWidths: tw,
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: r.map((c, j) => new TableCell({
        width: { size: tw[j], type: WidthType.DXA },
        margins: { top: 30, bottom: 30, left: 30, right: 30 },
        borders: {
          top: i === 0 ? LINE : (midrules.includes(i) ? { style: BorderStyle.SINGLE, size: 3, color: "000000" } : NONE),
          bottom: i === 0 || i === n - 1 ? LINE : NONE, left: NONE, right: NONE,
        },
        children: [new Paragraph({
          keepNext: i < n - 1, keepLines: true,
          alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: [new TextRun({ text: c, font: TIMES, size: PT(fontPt), bold: i === 0 || boldCells.some(([a, b]) => a === i && b === j) })],
        })],
      })),
    })),
  });
}
function captionTab(text) {
  return new Paragraph({ children: runs(text, { font: HELV, size: PT(10), bold: true }), alignment: AlignmentType.JUSTIFIED,
    spacing: { before: 120, after: 120 }, indent: { left: cm(0.8), right: cm(0.8) }, keepNext: true });
}

// ---------- conteúdo ----------
const corpo = [];
// título, autor, endereço
corpo.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 0 },
  children: [new TextRun({ text: "Previsão do nível d’água em rios do Rio Grande do Sul", bold: true, size: PT(16), font: TIMES })] }));
corpo.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 0 },
  children: [new TextRun({ text: "com redes neurais: o pré-processamento ajuda?", bold: true, size: PT(16), font: TIMES })] }));
corpo.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 0 },
  children: [new TextRun({ text: "Tállyson Emanoel Roques Izidio", bold: true }), new TextRun({ text: "1", bold: true, superScript: true })] }));
const end = ["Programa de Pós-Graduação em Ciência da Computação", "Universidade do Estado do Rio Grande do Norte (UERN) e",
  "Universidade Federal Rural do Semi-Árido (UFERSA)", "Av. Francisco Mota, s/n – Bairro Costa e Silva – Mossoró/RN – Brasil"];
end.forEach((t, i) => corpo.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: i === 0 ? 240 : 0, after: 0 },
  children: i === 0 ? [new TextRun({ text: "1", superScript: true }), new TextRun(t)] : [new TextRun(t)] })));

function resumo(label, text) {
  return new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 240, after: 0 }, indent: { left: cm(0.8), right: cm(0.8) },
    children: [new TextRun({ text: label + " ", bold: true, italics: true }), new TextRun({ text, italics: true })] });
}
corpo.push(resumo("Abstract.", "We forecast the water level of three rivers in Rio Grande do Sul (Brazil) for the next 24 hours, using the past level of each station, of neighbouring stations and rainfall. We compare ten models, from decision trees to recurrent, convolutional and Transformer networks, against the simple rule of repeating the last observed level. We also test whether two preprocessing techniques (STL decomposition and wavelet transform) improve the forecasts. The networks reduced the error by 11% to 30%, mostly for forecasts 3 to 12 hours ahead. Neither preprocessing technique brought a consistent gain. One day ahead, during the peak of the May 2024 flood, no model beat the simple rule."));
corpo.push(resumo("Resumo.", "Prevemos o nível d’água de três rios do Rio Grande do Sul para as próximas 24 horas, usando o nível passado da própria estação, de estações vizinhas e a chuva. Comparamos dez modelos, de árvores de decisão a redes recorrentes, convolucionais e Transformers, com a regra simples de repetir o último nível observado. Também testamos se duas técnicas de pré-processamento (decomposição STL e transformada wavelet) melhoram as previsões. As redes reduziram o erro de 11% a 30%, sobretudo nas previsões de 3 a 12 horas à frente. Nenhuma das técnicas de pré-processamento trouxe ganho consistente. Com um dia de antecedência, no pico da cheia de maio de 2024, nenhum modelo superou a regra simples."));

corpo.push(H("1. Introdução"));
corpo.push(P("As cheias de 2023 e 2024 no Rio Grande do Sul mostraram a importância de saber, com horas de antecedência, até onde um rio vai subir. Este trabalho prevê o nível d’água de uma estação de medição para cada uma das **próximas 24 horas**. É um problema de **regressão** (o alvo é um número, em cm), de **curto prazo** e com **vários passos à frente**; o modelo devolve as 24 horas de uma vez."));
corpo.push(P("O tempo é parte essencial do problema. A chuva cai, escoa até o rio e a onda de cheia desce de montante para jusante. Por isso, o nível daqui a algumas horas depende da chuva que já caiu e do que já passou pelas estações rio acima (**seta do tempo**). Para prever uma hora futura só se pode usar o que já foi medido (**causalidade estrita**). E a série tem **memória**: sobe rápido, desce devagar e cada hora é muito parecida com a anterior."));
corpo.push(P("Como a preparação dos dados pode pesar tanto quanto o modelo [Kong et al. 2025, Wen et al. 2023], perguntamos: **(P1)** as redes neurais erram menos que repetir o último valor e que os modelos de árvore? **(P2)** separar a série em componentes (STL e wavelet) melhora a previsão? **(P3)** como o erro cresce ao longo das 24 horas e na cheia de 2024? **(P4)** modelos recentes (DLinear e PatchTST) compensam o custo?"));

corpo.push(H("2. Dados e comportamento das séries"));
corpo.push(P("Usamos a base pública do IPH/UFRGS sobre as cheias de 2023 e 2024 [Paiva et al. 2025], com séries **horárias** de julho de 2022 a setembro de 2024 (**19.752 horas**). Os alvos são as três estações com menos falhas, cada uma numa bacia: rio da Prata, junto à barragem de uma pequena hidrelétrica (95,0% das horas medidas); rio Uruguai, em Iraí (99,9%); e rio do Peixe, em Tangará (99,0%) (Figura 1)."));
corpo.push(P("A série é **multivariada**: para cada alvo, o modelo recebe o nível da própria estação, o de até cinco estações vizinhas e a chuva de três pluviômetros da mesma bacia (7 a 9 variáveis). Vizinhas e chuva são **variáveis externas** conhecidas só até o momento da previsão; não usamos nada conhecido com antecedência (como previsão do tempo)."));
corpo.push(figure("sbc_fig0_series.png", 11.1));
corpo.push(captionFig("Figura 1. Nível das três estações e chuva média (barras azuis, eixo invertido). Laranja: validação; verde: teste."));
corpo.push(P("A Tabela 1 resume o comportamento das séries no treino. A autocorrelação próxima de 1 confirma que cada hora é quase igual à anterior. Os testes de estacionariedade (ADF e KPSS) discordam, o que é típico de séries que alternam regimes (estiagem e cheia). O ciclo diário praticamente não existe; domina a tendência de subida e descida das cheias. A chuva leva de 5 a 10 horas para chegar ao nível, e no rio Uruguai a vizinha logo acima antecipa o alvo em 3 horas (correlação de 0,67). Por isso usamos 72 horas de passado e prevemos a **variação** do nível, e não o nível absoluto."));
corpo.push(captionTab("Tabela 1. Comportamento das séries no treino. Força: de 0 (ausente) a 1 (dominante)."));
corpo.push(table([
  ["", "Rio da Prata", "Rio Uruguai", "Rio do Peixe"],
  ["Variação máxima do nível (m)", "8,2", "15,0", "4,7"],
  ["Autocorrelação com 1 h / 24 h", "0,998 / 0,89", "0,998 / 0,88", "0,997 / 0,80"],
  ["Força do ciclo diário / da tendência", "0,00 / 0,96", "0,10 / 0,93", "0,00 / 0,85"],
  ["Atraso entre chuva e nível (h)", "5", "10", "9"],
], [6.2, 2.6, 2.6, 2.6], { fontPt: 10 }));

corpo.push(H("3. Metodologia"));
corpo.push(P("**Exemplos e divisão.** Cada exemplo é uma janela com as últimas 72 horas de todas as variáveis, e o alvo são as 24 horas seguintes. A divisão é **cronológica**: treino até dezembro de 2023 (com as cheias daquele ano), validação de janeiro a março de 2024 (para ajustar e parar o treino) e teste de abril a setembro de 2024, com a cheia de maio. São cerca de 67/11/22%, para que a cheia mais extrema ficasse no teste."));
corpo.push(P("**Cuidados para não usar o futuro.** (i) A padronização usa média e desvio calculados só no treino. (ii) Falhas são preenchidas apenas repetindo o último valor, por até 6 horas; janelas ainda com falhas são descartadas. (iii) Leituras impossíveis, fora da faixa vista no treino, são removidas (233 valores, quase todos picos falsos de mais de 500 m numa vizinha). (iv) Uma janela só entra num período se as 96 horas (entrada e saída) estiverem dentro dele. (v) STL e wavelet são aplicados dentro de cada janela, só com as 72 horas de passado."));
corpo.push(P("**Pré-processamento (estudo de ablação).** Cada modelo foi treinado com três versões da entrada: **bruta** (só padronizada); **STL**, em que o nível do alvo é separado em tendência, ciclo diário e resíduo [Cleveland et al. 1990]; e **wavelet**, em que o nível é separado em uma parte lenta e três faixas de oscilações rápidas, a mais rápida concentrando o ruído do sensor [Percival e Walden 2000]."));
corpo.push(P("**Modelos.** Árvore de Decisão e XGBoost [Chen e Guestrin 2016], que recebem a janela como tabela de valores atrasados; CNN-1D, com duas camadas de convolução; WaveNet [van den Oord et al. 2016], com convoluções que só olham para trás e alcance que dobra a cada camada (1, 2, 4, …, 32 horas); as recorrentes SimpleRNN [Elman 1990], LSTM [Hochreiter e Schmidhuber 1997] e GRU [Cho et al. 2014]; o híbrido CNN-GRU, em que uma convolução resume a janela e uma GRU lê o resultado; e, como bônus, DLinear [Zeng et al. 2023] e PatchTST [Nie et al. 2023]. As referências mínimas são a **persistência** (repetir o último nível) e a **persistência sazonal** (repetir o nível de 24 horas antes). As redes usam PyTorch, Adam, erro quadrático e parada quando a validação não melhora por 10 épocas. Os hiperparâmetros vêm de busca em grade na validação do rio da Prata, e as sementes são fixas."));
corpo.push(P("**Medidas de erro.** No teste, em cm: **MAE** (erro médio absoluto), **RMSE** (pesa mais os erros grandes), **MASE** [Hyndman e Koehler 2006] (erro relativo ao de repetir a hora anterior) e **DTW** [Sakoe e Chiba 1978] (compara o formato das curvas, tolerando pequenos atrasos). Não usamos MAPE porque o nível parte de uma cota arbitrária (até 250 m), o que torna o erro percentual enganosamente pequeno. Medimos ainda o erro em cada hora à frente e na cheia, e usamos o teste de Diebold–Mariano [Diebold e Mariano 1995] para saber se dois modelos diferem de forma significativa."));

corpo.push(H("4. Resultados e discussão"));
corpo.push(P("**P1 – Comparação geral.** Quase todos os modelos erram menos que a persistência (Tabela 2), mas o ganho muda muito entre os rios. O melhor modelo de cada estação reduziu o erro em 30% no rio do Peixe (WaveNet com wavelet, de 8,5 para 6,0 cm), 21% no rio Uruguai (DLinear, de 45,5 para 35,8 cm) e só 11% no rio da Prata (WaveNet com wavelet, de 17,6 para 15,7 cm). O rio da Prata é o mais difícil porque a estação mede um reservatório, que varia com a operação da usina; lá, uma hora à frente, a persistência venceu todos os modelos. A WaveNet foi a rede mais regular (melhores MASE e DTW), e a GRU chegou perto com 30 vezes menos parâmetros. A persistência sazonal foi a pior, pois não há ciclo diário.", { noIndent: false }));
corpo.push(captionTab("Tabela 2. Erros no teste (cm), entrada bruta. Média: das três estações; Cheia: MAE de 29/04 a 15/06/2024. Custo: parâmetros e tempo de treino (s). Negrito: melhor da coluna."));
const T2 = [
  ["Modelo", "Prata MAE", "Prata RMSE", "Uruguai MAE", "Uruguai RMSE", "Peixe MAE", "Peixe RMSE", "MASE", "DTW", "Cheia", "Parâm.", "Tempo"],
  ["Persistência", "17,6", "38,3", "45,5", "88,2", "8,5", "15,5", "7,17", "23,9", "40,8", "–", "–"],
  ["Persist. sazonal", "28,4", "51,9", "46,3", "108,4", "12,6", "22,3", "10,22", "25,6", "63,5", "–", "–"],
  ["Árvore de Decisão", "18,8", "37,9", "44,3", "90,2", "7,2", "13,3", "7,23", "20,4", "43,4", "168", "2"],
  ["XGBoost", "17,3", "34,2", "41,7", "87,9", "6,7", "11,8", "6,68", "19,2", "42,2", "119", "61"],
  ["CNN-1D", "17,5", "34,8", "39,4", "83,7", "7,3", "12,0", "6,73", "18,3", "39,0", "79k", "21"],
  ["WaveNet", "16,5", "31,9", "37,5", "83,3", "6,1", "10,6", "6,25", "16,9", "39,5", "155k", "159"],
  ["SimpleRNN", "17,0", "33,9", "36,8", "81,2", "8,4", "13,9", "6,63", "17,8", "38,9", "6k", "8"],
  ["LSTM", "17,4", "32,8", "41,4", "88,0", "7,1", "11,9", "6,76", "18,6", "44,1", "21k", "17"],
  ["GRU", "16,1", "31,8", "38,3", "85,6", "7,1", "12,2", "6,32", "17,3", "41,1", "5k", "21"],
  ["CNN-GRU", "17,7", "33,9", "41,5", "87,0", "7,0", "11,9", "6,82", "18,7", "42,1", "8k", "14"],
  ["DLinear", "18,2", "34,5", "35,8", "80,1", "7,7", "12,9", "6,77", "17,5", "40,1", "4k", "4"],
  ["PatchTST", "18,4", "35,0", "39,5", "85,5", "6,3", "10,9", "6,80", "18,0", "40,2", "184k", "196"],
];
corpo.push(table(T2, [2.45, 1.15, 1.15, 1.3, 1.3, 1.15, 1.15, 1.1, 0.95, 1.05, 1.15, 1.05], {
  fontPt: 8, midrules: [3, 5, 11],
  boldCells: [[9, 1], [9, 2], [11, 3], [11, 4], [6, 5], [6, 6], [6, 7], [6, 8], [7, 9]] }));
corpo.push(P("**P3 – Erro ao longo das 24 horas e cheia.** O erro cresce rápido nas primeiras horas (Figura 2a): para a persistência, vai de 4,7 cm em 1 hora para 18,8 cm em 6 horas e 30,0 cm em 24 horas. As redes ganham mais entre 3 e 12 horas (a WaveNet erra 32% menos em 3 horas e 21% menos em 12 horas), mas em 24 horas a vantagem cai para 1 a 5%. Isso é físico: vizinhas e chuva antecipam o alvo em até cerca de 12 horas, e sem previsão de chuva o passado não anuncia o dia seguinte. Na cheia do rio Uruguai (Figura 2b), a previsão feita 6 horas antes acompanha a subida; a de 24 horas chega um dia atrasada, como a persistência. Nesse rio, a persistência teve o menor erro durante a cheia; já no rio do Peixe a WaveNet reduziu esse erro de 11,4 para 6,6 cm."));
corpo.push(figure("sbc_fig1_horizonte_cheia.png", 12));
corpo.push(captionFig("Figura 2. (a) MAE para cada hora à frente, média das estações, entrada bruta. (b) Cheia de maio de 2024 no rio Uruguai: observado, previsões do DLinear feitas 6 e 24 horas antes e persistência de 24 horas (sem janelas válidas após 05/05, por falhas numa vizinha)."));
corpo.push(P("**P2 – Estudo de ablação.** Nenhuma das técnicas trouxe ganho consistente (Tabela 3). As variações ficaram entre 4,2% de melhora e 5,3% de piora, e cada técnica melhorou cerca de metade das 30 combinações, como ao acaso. No teste estatístico, a STL foi melhor em 6 casos e pior em 5, e a wavelet, melhor em 3 e pior em 4. Ganharam modelos que não extraem padrões multiescala sozinhos (XGBoost: −3,6% com wavelet, nas 3 estações; CNN-GRU); perderam DLinear e PatchTST, que já decompõem ou agregam o sinal. Como as séries são suaves e sem ciclo diário, decompor o próprio sinal traz pouca informação nova; o que ajuda são as vizinhas e a chuva, que chegam antes."));
corpo.push(captionTab("Tabela 3. Ablação: MAE médio (cm) com entrada bruta e variação com STL e wavelet (negativo é melhora). Mel.: estações com melhora. DM: casos significativos a favor/contra a técnica."));
const T3 = [
  ["Modelo", "Bruto MAE", "STL Var. (%)", "STL Mel.", "STL DM", "Wavelet Var. (%)", "Wavelet Mel.", "Wavelet DM"],
  ["Árvore de Decisão", "23,44", "+1,1", "1/3", "0/1", "+1,5", "0/3", "0/0"],
  ["XGBoost", "21,88", "−4,2", "2/3", "2/0", "−3,6", "3/3", "1/0"],
  ["CNN-1D", "21,43", "+1,0", "1/3", "0/0", "+2,0", "1/3", "0/0"],
  ["WaveNet", "20,04", "+0,7", "1/3", "0/0", "−1,4", "2/3", "0/0"],
  ["SimpleRNN", "20,73", "+0,4", "2/3", "2/0", "−2,1", "2/3", "1/0"],
  ["LSTM", "21,96", "−3,9", "3/3", "1/0", "−1,2", "2/3", "0/0"],
  ["GRU", "20,49", "+5,3", "1/3", "0/1", "+3,9", "1/3", "1/1"],
  ["CNN-GRU", "22,08", "−1,6", "3/3", "1/0", "−3,9", "3/3", "0/0"],
  ["DLinear", "20,57", "+2,4", "0/3", "0/1", "+1,5", "1/3", "0/1"],
  ["PatchTST", "21,41", "+2,9", "0/3", "0/2", "+4,9", "0/3", "0/2"],
  ["Total", "", "", "14/30", "6/5", "", "15/30", "3/4"],
];
const negs = [];
T3.forEach((r, i) => { if (i > 0) [2, 5].forEach((j) => { if (r[j].startsWith("−")) negs.push([i, j]); }); });
corpo.push(table(T3, [3.0, 1.6, 1.7, 1.4, 1.3, 1.9, 1.5, 1.6], { fontPt: 9, midrules: [11], boldCells: negs }));
corpo.push(P("**Curvas de aprendizado.** Em todas as redes, o erro de treino continua caindo enquanto o de validação estabiliza ou sobe já nas primeiras épocas (Figura 3). Isso indica **mudança no comportamento dos dados**: o treino tem as cheias de 2023 e a validação (verão de 2024) quase não tem eventos, o que tornou a parada antecipada decisiva."));
corpo.push(figure("sbc_fig2_aprendizado.png", 9.3));
corpo.push(captionFig("Figura 3. Curvas de aprendizado no rio da Prata (entrada bruta): erro de treino (azul) e de validação (vermelho). Pontilhado: época escolhida pela parada antecipada."));
corpo.push(P("**P4 – Modelos recentes (bônus).** Escolhemos o DLinear, que aposta num modelo linear com tendência separada [Zeng et al. 2023], e o PatchTST, que divide a série em pedaços para um Transformer [Nie et al. 2023]. O DLinear (4 mil parâmetros, 4 s de treino) foi o melhor no rio Uruguai e uma hora à frente. O PatchTST (184 mil parâmetros, cerca de 200 s) foi o pior em 24 horas: com poucos milhares de exemplos e cheias raras, o custo 50 vezes maior não se pagou."));

corpo.push(H("5. Conclusão"));
corpo.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 120 }, children: [
  ...runs("As redes erraram de 11% a 30% menos que a persistência (mais entre 3 e 12 horas), STL e wavelet não ajudaram de forma consistente e, um dia antes do pico da cheia do rio Uruguai, nenhum modelo superou a persistência: nessas séries, o que importa são as vizinhas e a chuva. **Limitações:** três estações, um período de teste, uma semente e poucas janelas válidas na cheia. **Próximos passos:** previsão de chuva como variável futura, vizinhas escolhidas pelo tempo de viagem da água [Kratzert et al. 2018], tratamento de falhas sem descarte e modelos pré-treinados (TimesFM, Chronos). **Código (Colab):** "),
  new ExternalHyperlink({ link: "https://github.com/tallyson-izidio/nivel-dagua-dtsf",
    children: [new TextRun({ text: "https://github.com/tallyson-izidio/nivel-dagua-dtsf", font: "Courier New", size: PT(11) })] }),
  new TextRun("."),
] }));

corpo.push(H("Referências"));
const refs = [
  "Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD*, pages 785–794.",
  "Cho, K., van Merriënboer, B., Gulcehre, C., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of EMNLP*, pages 1724–1734.",
  "Cleveland, R. B., Cleveland, W. S., McRae, J. E., and Terpenning, I. (1990). STL: a seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics*, 6(1):3–73.",
  "Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3):253–263.",
  "Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2):179–211.",
  "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8):1735–1780.",
  "Hyndman, R. J. and Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4):679–688.",
  "Kong, X., Chen, Z., Liu, W., et al. (2025). Deep learning for time series forecasting: a survey. *International Journal of Machine Learning and Cybernetics*. doi:10.1007/s13042-025-02560-w.",
  "Kratzert, F., Klotz, D., Brenner, C., Schulz, K., and Herrnegger, M. (2018). Rainfall–runoff modelling using Long Short-Term Memory (LSTM) networks. *Hydrology and Earth System Sciences*, 22:6005–6022.",
  "Nie, Y., Nguyen, N. H., Sinthong, P., and Kalagnanam, J. (2023). A time series is worth 64 words: long-term forecasting with transformers. In *International Conference on Learning Representations (ICLR)*.",
  "Paiva, R. C. D., Collischonn, W., Fan, F. M., et al. (2025). Caracterização e modelagem das cheias de 2023 e 2024 no Rio Grande do Sul em escala regional (v2). Zenodo, doi:10.5281/zenodo.16929471.",
  "Percival, D. B. and Walden, A. T. (2000). *Wavelet Methods for Time Series Analysis*. Cambridge University Press.",
  "Sakoe, H. and Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 26(1):43–49.",
  "van den Oord, A., Dieleman, S., Zen, H., et al. (2016). WaveNet: a generative model for raw audio. arXiv:1609.03499.",
  "Wen, Q., Zhou, T., Zhang, C., et al. (2023). Transformers in time series: a survey. In *Proceedings of the International Joint Conference on Artificial Intelligence (IJCAI)*, pages 6778–6786.",
  "Zeng, A., Chen, M., Zhang, L., and Xu, Q. (2023). Are transformers effective for time series forecasting? In *Proceedings of the AAAI Conference on Artificial Intelligence*, pages 11121–11128.",
];
refs.forEach((r) => corpo.push(new Paragraph({ children: runs(r), alignment: AlignmentType.JUSTIFIED,
  spacing: { before: 120, after: 0 }, indent: { left: cm(0.5), hanging: cm(0.5) } })));

const doc = new Document({
  creator: "Tállyson Emanoel Roques Izidio",
  title: "Previsão do nível d’água em rios do Rio Grande do Sul com redes neurais",
  styles: { default: { document: { run: { font: TIMES, size: PT(12) } } } },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: cm(3.5), bottom: cm(2.5), left: cm(3), right: cm(3) } } },
    children: corpo,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(process.argv[2] || "artigo_sbc.docx", b); console.log("ok"); });
