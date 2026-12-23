<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-pt-BR-dark.svg">
  <img src="assets/brand/banner-pt-BR-light.svg" width="100%" alt="Acurácia sem vantagem econômica. Em unidades de preço, a LSTM perde para o preço de ontem em todos os ativos testados.">
</picture>

<h3>Anatomia de um previsor LSTM de preços auditado contra o passeio aleatório: a acurácia da previsão não se converteu em retorno ajustado ao risco</h3>

![License: Apache-2.0 (code)](https://img.shields.io/badge/code-Apache--2.0-blue)
![License: CC BY 4.0 (text, figures, results)](https://img.shields.io/badge/text%20%26%20results-CC%20BY%204.0-lightgrey)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![verify](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml/badge.svg)](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml)
[![REUSE compliant](https://img.shields.io/badge/REUSE-compliant-green.svg)](REUSE.toml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18547/badge)](https://www.bestpractices.dev/projects/18547)

[English](README.md) · **Português (Brasil)** · [Español](README.es.md) · [Italiano](README.it.md) · [עברית](README.he.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-pt-BR-dark.svg">
  <img src="assets/brand/findings-pt-BR-light.svg" width="100%" alt="Quatro achados. Em unidades de preço, o MAPE da LSTM é 10,51% contra 3,31% do passeio aleatório no BTC e 10,04% contra 1,40% na MSFT. O intervalo de 95% do Sharpe diário da estratégia long-short executada contém zero nos dois ativos, e com 25 pontos-base de custos o retorno acumulado é -49,8% e -32,1%. Na unidade normalizada o BTC tem o menor MAPE em 16 de 20 sementes (p = 0,007), em unidades de preço em 9 de 20 (p = 0,26). Na Parte II a rede perde para o passeio aleatório em todas as 56 séries.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/replicate-dark.gif">
  <img src="assets/demo/replicate-light.gif" width="100%" alt="Gravação do terminal: make_provenance.py --verify confere o hash da cadeia dos arquivos distribuídos, depois run_all.py confere os resultados congelados entre si, roda os testes que travam os números publicados e termina com provenance verified.">
</picture>
<p align="center"><sub>Execução real, gravada com <a href="https://github.com/charmbracelet/vhs">vhs</a> a partir dos roteiros em <a href="assets/demo/">assets/demo/</a> depois do selo final.</sub></p>

> [!IMPORTANT]
> Uma LSTM que previu o preço diário do Bitcoin e da Microsoft foi reexecutada e medida em unidades de preço contra uma
> regra que repete o preço de ontem, o passeio aleatório. A rede perde nos dois: no Bitcoin o MAPE dela é 10.51% contra
> 3.31%. Depois dos custos, a estratégia long-short baseada nela perde dinheiro nos dois ativos. O estudo de caso original, do mesmo autor,
> tinha medido os erros em valores normalizados, não em preços.
>
> A Parte II repete o teste em outros dados, sob um protocolo fixado, pelo registro do autor, antes da execução: a rede perde para o passeio
> aleatório nas 56 séries de câmbio e de criptoativos, e nenhum dos outros previsores o supera de forma significativa no
> teste principal.

## O artigo

O artigo por trás deste repositório (em português, com resumo em inglês) é distribuído em [`docs/paper/`](docs/paper/) (PDF e DOCX), com o DOI do seu próprio registro: https://doi.org/10.5281/zenodo.25532922. Todo número
de dois ou mais dígitos citado nesta página (exceto algumas constantes declaradas, como a página 36 e o ano 2006, e certas categorias textuais que a extração ignora; conferido como conjunto, não linha a linha) está listado, com a expressão do artefato que o calcula, em [`tests/test_paper_numbers.py`](tests/test_paper_numbers.py) e [`tests/test_paper_numbers_part2.py`](tests/test_paper_numbers_part2.py), que os conferem contra os artefatos congelados (as conferências que exigem os dados não distribuídos são puladas); `python verify_paper_numbers.py --paper CAMINHO` procura no Markdown do artigo, que não é distribuído, os números de tabela listados, sem conferir sinal nem contexto. As figuras têm rótulos em português, como no artigo.

| Edição | Situação |
|---|---|
| Português (Brasil), original: *Acurácia sem vantagem econômica: anatomia de um previsor LSTM auditado contra o passeio aleatório* | Final; PDF e DOCX em `docs/paper/`, DOI https://doi.org/10.5281/zenodo.25532922 |
| Inglês, espanhol, italiano, hebraico | Nenhuma edição nesses idiomas faz parte deste pacote |

## O que este trabalho contribui

1. **Uma reexecução determinística com toda a cadeia exposta.** O pipeline do estudo original (sete indicadores
   técnicos, janelas de 10 dias, uma camada LSTM, uma simulação de estratégia) é reexecutado sobre dados congelados com
   semente fixa, e cada previsão é persistida, de modo que todo número reportado pode ser rederivado das previsões congeladas
   sem TensorFlow por quem tiver os dados de preço e o arquivo de previsões (exceto os hashes dos dados, o limite de fidelidade e, para a MSFT, o MASE canônico, as contagens de linhas e as datas, que vêm do arquivo congelado; o resumo de várias sementes vem da tabela por semente `output/tables/multiseed_metrics.csv`, que é distribuída); os dados e as previsões não são distribuídos, então neste repositório os números são
   evidência congelada (veja "Congelado, não rederivável por terceiros").
2. **As camadas de avaliação que o estudo original omitiu, sobre as mesmas previsões.** Métricas em unidades de preço, a
   referência do passeio aleatório com MASE, o teste de Diebold-Mariano com variância robusta a autocorrelação, o teste
   direcional de Pesaran-Timmermann, custos de transação, intervalos de Sharpe por block bootstrap e um estudo de
   estabilidade com 20 sementes.
3. **Uma anatomia medida da distância entre acurácia e retorno.** Nesta reexecução, a unidade do MAPE sozinha inverte
   o ordenamento entre os dois ativos; o estudo original leu o ordenamento normalizado como "criptoativo mais previsível
   que uma ação blue-chip", e os MAPE exatos em preço desse ordenamento histórico não se recuperam sem os vetores de previsão dele, que não estão disponíveis; supondo os mesmos preços de teste e o mesmo mínimo de treino, os MAPE normalizados arquivados implicam que o Bitcoin também tinha o menor MAPE em preço.
   O artigo apresenta isso como uma instância de um princípio já formalizado na literatura de avaliação de previsões, não
   como um princípio novo; a contribuição é confirmatória e uma autoauditoria.
4. **Um segundo teste sob regras fixadas antes de rodar (Parte II).** Um protocolo com critério de decisão para cinco das seis
   afirmações (a sexta é uma medida) recebeu hash e carimbo externo de data (o registro da execução, `part2/parte-ii/saida/execucao.jsonl.gz`, anota o início da execução depois do carimbo pelo próprio relógio; o registro declara esses horários por conta própria e não prova sozinho que a execução veio depois do carimbo), e depois foi
   executado em 56 séries. O registro congelado (protocolo com as emendas datadas, código, cadeia de hash, tabelas de
   resultado) está em [`part2/`](part2/README.md).

## Em resumo

| Item | Valor |
|---|---|
| Ativos | BTC-USD (Kaggle, fonte CoinMarketCap) e MSFT (Yahoo Finance via `yfinance`, preços ajustados) |
| Amostra | 1890 observações diárias pareadas de 2014-01-02 a 2021-07-06; 1870 após o aquecimento dos indicadores |
| Partição | 70/30 no tempo: 1309 para treino, 551 previsões de 2019-04-30 a 2021-07-06 |
| Modelo | LSTM(64) + Dense(1), janela de 10 dias, 20 épocas, lote 16, Adam, MSE |
| Sementes | 42 na execução principal; 20 sementes (1 a 20) no estudo de estabilidade |
| Referência | passeio aleatório: o fechamento de ontem como previsão de hoje |
| Incerteza | 10000 reamostragens bootstrap, blocos circulares de 20 dias, intervalos de 95% |
| Custos | 0, 10 e 25 pontos-base por unidade de giro |
| Parte II: séries | 56 séries diárias: 10 taxas de câmbio contra o real (Banco Central do Brasil, PTAX), 37 contra o euro (Banco Central Europeu) e 9 criptoativos (o conjunto do Kaggle da Parte I) |
| Parte II: esquema | janela móvel: cada dobra treina nas 500 observações anteriores e prevê cada um dos 21 dias seguintes um passo à frente (a última dobra de quase todas as séries é mais curta) (a rede não é retreinada dentro da dobra), com o escalonador ajustado só na janela de treino da dobra; 12802 dobras, 268143 dias previstos |
| Parte II: previsores | passeio aleatório, deriva, ARIMA, suavização exponencial, Theta, NLinear, a LSTM da Parte I com os hiperparâmetros originais (LSTM de nível) e a mesma LSTM com alvo em retorno logarítmico; as LSTMs rodam com cinco sementes e usa-se a mediana das previsões |
| Parte II: teste principal | por série, diferença média do erro absoluto escalado (o erro absoluto sobre a variação absoluta diária média na janela de treino da dobra) contra o passeio aleatório sobre o seu erro-padrão de longo prazo (Newey-West), bilateral a 5%, correção de Holm sobre as 56 séries; em janela móvel é o teste incondicional de Giacomini e White (2006) |

## Início rápido

```bash
python -m pip install -r requirements.txt pytest   # Python 3.11 ou mais novo; TensorFlow não é necessário
python run_all.py                                  # Trilha 1: integridade -> resultados derivados -> testes -> selo
```

Final esperado da saída:

```text
derivation verified
...
provenance verified: <chain hash> (<n> files)
```

Trilha 2 (retreino, lenta) exige TensorFlow e os arquivos originais de preços e atributos de ao menos um ativo, que não
são distribuídos: `python run_all.py --full`. O que cada trilha prova, e o que não pode ser
reexecutado, está em [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (em inglês).

Sem instalar nada: [`colab/replication.ipynb`](colab/replication.ipynb) ([abrir no Colab](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)) clona o repositório, instala os requisitos fixados por hash e roda a Trilha 1, com os mesmos limites (nenhum dado de preço é distribuído).

## Resultados

Todos os valores vêm da execução congelada (semente 42), salvo indicação; período de teste, unidades de preço.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/results-pt-BR-dark.svg">
  <img src="assets/brand/results-pt-BR-light.svg" width="100%" alt="MAPE em unidades de preço, LSTM contra o passeio aleatório: BTC 10,51% e 3,31%; MSFT 10,04% e 1,40%.">
</picture>

**Erro contra o passeio aleatório (550 dias comuns; o MASE canônico da LSTM usa os seus 551).** O MASE canônico se lê contra o valor do próprio passeio aleatório
(6.73 e 4.09), não contra 1; a razão dos erros absolutos médios acima de 1 significa perder para o passeio aleatório.

| Métrica | BTC LSTM | BTC passeio aleatório | MSFT LSTM | MSFT passeio aleatório |
|---|---|---|---|---|
| MAPE em preço (%) | 10.51 | 3.31 | 10.04 | 1.40 |
| RMSE em preço (US$) | 7649 | 1270 | 27.18 | 3.57 |
| MAE em preço (US$) | 3678 | 676 | 20.88 | 2.47 |
| MASE, canônico (denominador do treino) | 36.6 | 6.73 | 34.6 | 4.09 |
| Erro absoluto médio contra o passeio aleatório (denominador do teste) | 5.44 | 1 (referência) | 8.46 | 1 (referência) |

O teste de Diebold-Mariano com variância de Newey-West (12 e 20 defasagens) rejeita a igualdade de acurácia em favor do
passeio aleatório em todas as combinações de perda (quadrática ou percentual) e ativo: z de pelo menos 2.155, p abaixo de 0.05.

**A unidade da métrica.** MAPE (%) das mesmas 551 previsões em duas unidades.

| | Estudo original (normalizado) | Reexecução, normalizado | Reexecução, preço | 20 sementes, normalizado | 20 sementes, preço |
|---|---|---|---|---|---|
| BTC | 10.26 | 10.59 | 10.49 | 12.24 ± 1.26 | 12.13 ± 1.25 |
| MSFT | 16.25 | 11.79 | 10.03 | 13.70 ± 2.10 | 11.63 ± 1.78 |

Na unidade normalizada o BTC tem o MAPE menor em 16 de 20 sementes (teste t pareado, p = 0.007), o ordenamento que o
estudo original achou contraintuitivo. Em unidades de preço o BTC é menor em 9 de 20 sementes (p = 0.26, sem diferença detectável nesta amostra), de modo que o
ordenamento se inverte em 7 dessas 16 sementes, como na semente 42. As previsões do estudo original não foram preservadas, mas os MAPE normalizados arquivados limitam o MAPE dele em preço
(análise adicional, `scripts/historical_bound.py`): entre 9.8% e 10.3% no BTC e entre 11.9% e 14.5% na MSFT, se a execução original
usou os mesmos preços de teste e o mesmo mínimo do escalonador. O BTC fica abaixo da MSFT em preço, de modo que a unidade
não explica o ordenamento que o estudo original leu.

![Figura 1: MAPE por semente de treino nas duas unidades](output/figures/fig1_scale_artifact.png)

**Direção.** Acurácia direcional simétrica (sinal da variação prevista contra o sinal da variação real): 49.5% para o BTC
(Pesaran-Timmermann p = 0.65) e 47.3% para a MSFT (p = 0.069), contra 53.1% e 55.8% da regra trivial "sempre alta".

**Estratégias.** Sharpe diário (taxa livre de risco zero) com intervalo de 95% por block bootstrap, e retorno acumulado no
período de teste. A long-short é a que o código original executou; a long-cash é a que o texto original descreveu.

| Estratégia | Sharpe | Intervalo de 95% | Retorno, 0 bps | Retorno, 25 bps |
|---|---|---|---|---|
| BTC long-short (executada) | +0.018 | [-0.078, +0.101] | -17.1% | -49.8% |
| BTC long-cash (descrita) | +0.129 | [+0.055, +0.199] | +531.7% | +399.8% |
| BTC buy-and-hold | +0.094 | [+0.011, +0.184] | +539.8% | +538.2% |
| MSFT long-short (executada) | -0.008 | [-0.136, +0.108] | -19.5% | -32.1% |
| MSFT long-cash (descrita) | +0.069 | [+0.014, +0.112] | +30.5% | +23.5% |
| MSFT buy-and-hold | +0.078 | [+0.018, +0.159] | +118.1% | +117.6% |

O Sharpe da long-cash no BTC é maior que o do buy-and-hold, mas a diferença pareada não é significativa em nenhum dos
ativos (BTC +0.036, intervalo [-0.045, +0.109]; MSFT -0.009, intervalo [-0.126, +0.083]), e a estratégia fica posicionada
em apenas uma fração dos dias (36.9% no BTC, 2.7% na MSFT).

![Retorno acumulado das estratégias](output/figures/fig5_cumulative_strategies.png)

**Dois mecanismos.** A previsão acompanha o fechamento anterior com defasagem modesta (correlação com o fechamento de ontem 0.9794
contra 0.9778 com o de hoje, no BTC) e, fora da faixa que o escalonador viu no treino, colapsa em nível: no pico do BTC
de 2021-04-13 (US$ 63503) o modelo previu US$ 35814, um erro de -43.6%.

### Parte II: 56 séries sob regras fixadas antes de rodar

O protocolo fixou seis afirmações, cinco com o critério que as confirmaria e uma (P6) como medida, num documento congelado antes da execução (pelo registro do autor). C marca uma
conferência, que depende pouco ou nada da habilidade dos modelos (só *w* vem apenas dos preços; C1 e C3 comparam grandezas com os erros das previsões, e a contagem empírica da C2 classifica as comparações por esses erros, embora a C2 em si seja uma identidade algébrica); P marca uma previsão, que depende
de saída de modelo que, segundo o registro do autor, ninguém tinha visto; P6 é a exceção, uma medida só com preços que já tinha sido vista. A seguir, *w* é o fator pelo qual a unidade normalizada multiplica o erro
percentual de um dia (o preço dividido pela sua distância ao mínimo da janela de treino; depende só dos preços), ρ é a
razão entre o MAPE normalizado e o MAPE em preço de uma série nos mesmos dias elegíveis (valor normalizado acima de 0.01; as linhas de MAPE em preço abaixo usam todos os dias), *S* = 1 - MAE do previsor / MAE do passeio aleatório
(zero ou menos significa que o previsor não ganha), e *B* é o viés relativo médio de nível.

| Afirmação | Critério para confirmar | Resultado | Veredito |
|---|---|---|---|
| C1. A razão ρ da LSTM de nível segue a mediana de *w*, calculada só com preços (53 séries do estrato "livre": razão máximo/mínimo de ao menos 1.10, o que inclui USDT/USD) | correlação de postos de ao menos 0.90 | 0.97, intervalo de 95% [0.94, 0.97] | confirma |
| C2. A condição de discordância classifica todos os pares | todos os pares | 12320 de 12320 | identidade, verificada no código |
| C3. Dentro de cada classe, o erro em preço da LSTM de nível acompanha o do passeio aleatório | correlação de postos de ao menos 0.80 nas três classes | 0.77, 0.99, 0.68 | inconclusivo |
| P4. A LSTM de nível não ganha do passeio aleatório em nenhuma série | *S* igual a zero ou menor nas 56 | nenhuma série com *S* positivo | confirma |
| P5. Com o escalonador reajustado a cada dobra, o colapso de nível no BTC diminui | *B* abaixo de 0.0366 em módulo e *S* acima de -4.4425 | 0.0017 e -1.03 (as 551 datas de teste da Parte I); 0.0028 e -1.20 (os 799 dias corridos do mesmo intervalo) | confirma |
| P6. Em janela móvel a regra sobre valores normalizados pequenos exclui parte dos dias | medida, sem critério | mediana de 3.7% dos dias | relatada |

Em C3 as três correlações são, na ordem, as do câmbio contra o real, do câmbio contra o euro e dos criptoativos. Em P5
o programa de avaliação aplicou o critério aos 799 dias corridos onde o texto do protocolo dizia as 551 datas de teste
da Parte I; as duas leituras satisfazem o critério e a diferença está registrada como emenda.

**O fator da unidade por classe de ativo** (medianas entre as séries de cada classe; descritivo, fora das afirmações do protocolo).

| Grandeza | Contra o real | Contra o euro | Criptoativos |
|---|---|---|---|
| Séries | 10 | 37 | 9 |
| Fator *w*, mediana dentro de cada série, janela móvel | 5.91 | 12.89 | 1.49 |
| Fator *w*, média dentro de cada série nos dias acima do mínimo de treino, corte único 70/30 | 1.34 | 3.88 | 1.01 |
| Dias excluídos pela regra, valor normalizado até 0.01 (%) | 4.08 | 4.04 | 2.07 |
| Passeio aleatório: MAPE em preço (%) | 0.70 | 0.39 | 3.83 |
| Passeio aleatório: MAPE normalizado (%) | 8.03 | 8.05 | 6.88 |
| Passeio aleatório: razão ρ | 11.70 | 21.72 | 1.70 |
| LSTM de nível: MAPE em preço (%) | 1.20 | 0.65 | 9.25 |
| LSTM de nível: MAPE normalizado (%) | 13.41 | 13.58 | 16.45 |
| LSTM de nível: razão ρ | 11.12 | 21.19 | 1.80 |
| LSTM de nível: ganho *S* | -0.72 | -0.70 | -1.26 |

Só com o passeio aleatório, a unidade normalizada faz dos criptoativos a classe de menor erro, quando em preço o erro deles é de
cinco a dez vezes o do câmbio. Nos oito previsores, 7357 das 12320 comparações entre duas séries são ordenadas pela
unidade normalizada de modo oposto ao preço: 944 dos 1540 pares com o passeio aleatório e 859 com a LSTM de nível. A regra que exclui os dias com valor normalizado de até 0.01 retira uma mediana de 3.7% dos dias (cerca de 19.1% na série com mais), e 51 das 56 séries têm ao menos
um dia assim. Contando todos os dias em que o preço difere do mínimo da janela, as mesmas comparações dão 785 dos 1540 pares com o passeio aleatório, 749 com a LSTM de nível e 6265 das 12320: 51.0% dos pares com o passeio aleatório, 48.6% com a LSTM de nível e 50.9% de todas as comparações, contra 61%, 56% e 60% pela regra do protocolo: a inversão continua uma maioria magra no agregado e cai abaixo da metade para a LSTM de nível.

**Os sete previsores contra o passeio aleatório** (teste principal depois da correção de Holm sobre as 56 séries;
"contra" quando a perda média do previsor é a maior).

| Previsor | Ganho *S*, mediana | Séries com *S* positivo | Rejeições contra | Rejeições a favor | Séries no conjunto de confiança de modelos |
|---|---|---|---|---|---|
| Deriva | -0.0013 | 4 | 4 | 0 | 39 |
| ARIMA | -0.0062 | 2 | 13 | 0 | 27 |
| Suavização exponencial | -0.0014 | 6 | 1 | 0 | 45 |
| Theta | -0.0008 | 15 | 2 | 0 | 45 |
| NLinear | -0.0168 | 1 | 49 | 0 | 6 |
| LSTM de nível | -0.7195 | 0 | 56 | 0 | 3 |
| LSTM com alvo em retorno logarítmico | -0.0406 | 0 | 50 | 0 | 8 |

O ganho *S* da LSTM de nível vai de -2.50 a -0.20. O conjunto de confiança de modelos (análise secundária) mantém o
passeio aleatório nas 56 séries. Duas análises fora do teste principal vão em sentido contrário e são relatadas: o teste
de Clark-West, que o protocolo previa só para o ARIMA, unilateral e sem correção de Holm, sob outra hipótese nula,
rejeita a favor do ARIMA em 13 das 56 séries (restaria uma com a correção de Holm: USDT/USD, uma stablecoin); e a sensibilidade com janela
expansiva tem uma rejeição a favor de um previsor (deriva, lira turca contra o euro). A correção de Harvey não muda
nenhuma das 392 decisões do teste sem correção.
## O que é e o que não é afirmado

| Afirmado | Não afirmado |
|---|---|
| Neste caso os números de acurácia originais vieram de uma unidade normalizada, e em unidades de preço a LSTM é pior que o passeio aleatório em todo ativo e perda testados | Que o aprendizado profundo não possa agregar valor em finanças: a literatura o encontra em cortes transversais de muitos ativos e em dados de livro de ordens, que este estudo não toca |
| Nesta reexecução o ordenamento entre ativos se inverte com a unidade da métrica | Que o mesmo valha para outros ativos, outros períodos ou um protocolo walk-forward: são dois ativos, uma partição fixa 70/30 e uma LSTM de camada única |
| A acurácia direcional é indistinguível do acaso e fica abaixo da regra "sempre alta"; o Sharpe da estratégia executada é indistinguível de zero | Que os índices de Sharpe sejam corrigidos por múltiplos testes: não são; quatro dos seis intervalos do Sharpe diário excluem o zero no lado positivo (long-cash e comprar e manter, nos dois ativos), o que não sustenta afirmação de habilidade: a diferença pareada contra comprar e manter contém zero nos dois ativos |
| Na Parte II, em 56 séries e sob critérios escritos antes de rodar, a LSTM de nível não ganha do passeio aleatório em nenhuma série, e o fator pelo qual a unidade normalizada multiplica o erro percentual pode ser calculado só com preços | Que a LSTM de nível seja o melhor que essa arquitetura consegue: ela roda com os hiperparâmetros originais, sem ajuste; o que se afirma é o desempenho histórico destas previsões nestes períodos |
| O protocolo da Parte II foi congelado por hash e ancorado por carimbo externo de data; o registro da execução (`part2/parte-ii/saida/execucao.jsonl.gz`) anota o lançamento da execução depois dele, pelo próprio relógio | Que a Parte II seja um pré-registro em registro público: é um protocolo datado por hash, escrito depois de o autor ver os preços e antes de qualquer previsão, segundo o registro do autor. Os carimbos mostram que o protocolo existia até o bloco de ancoragem; não datam o lançamento da execução nem excluem previsões anteriores, e a ordem dos elos seguintes (código, previsões, resultados) vem do registro do autor |
| C1, C2 e P6 são conferências e uma medida, não previsões | Que as séries tenham sido escolhidas às cegas: a regra de admissão (comprimento mínimo, tamanho da janela, limiares) foi fixada depois de ver o fator da unidade calculado só com preços |
| Todo número citado nesta página é carregado pelos artefatos congelados; com os dados e as previsões privados, `scripts/derive_results.py` rederiva a maior parte dos resultados da Parte I; `part2/parte-ii/numeros_texto.py` reescreve os agregados da Parte II do artigo a partir das tabelas de resultados distribuídas e do registro da P5, e `tests/test_errata_numbers.py` calcula as contagens com todos os dias; as cifras do estudo original são constantes do código, e os limites históricos são calculados por `scripts/historical_bound.py` a partir das previsões arquivadas e guardados em `data/historical_bound.json`; numa cópia limpa todos são carregados dos resultados congelados | Que isto seja recomendação de investimento, ou que os custos aqui (lineares, 10 a 25 bps) sejam os de qualquer mercado real |

**Congelado, não rederivável por terceiros.** As duas séries: os arquivos de preço do BTC e da MSFT são dados do provedor e
não estão neste repositório (BTC: os termos da CoinMarketCap proíbem a redistribuição, e o rótulo CC0 da listagem do Kaggle não
cura isso; MSFT: Yahoo Finance), e preços ajustados mudam com o tempo (ver [`data/README.md`](data/README.md), que diz como
obter o arquivo do BTC). Os arquivos de previsões (`output/predictions.npz` e sua parte do BTC `output/predictions_btc.npz`)
também não são distribuídos, porque guardam o fechamento do período de teste. O custo é direto: sem baixar os dados, um
terceiro não recalcula os números de nenhum dos dois ativos. O que uma cópia limpa sustenta é a integridade dos arquivos
distribuídos e a consistência interna dos resultados congelados; `derive_results.py` imprime `[carried] BTC block` e
`[carried] MSFT block`, e os testes que dependem dos arquivos ausentes são pulados, cada um citando o arquivo. Quem obtiver os
dados (hashes em `data/README.md`) e o arquivo completo (hash em `data/README.md`; colocado em `output/predictions.npz`)
recupera a rederivação dos resultados da Parte I (os hashes, o desvio de fidelidade, os metadados da amostra do MSFT e o MASE canônico são copiados, não recalculados). Quatro figuras são distribuídas só em PNG, e alguns preços isolados permanecem e estão
declarados em [`NOTICE`](NOTICE) e `data/README.md`. Os números do
estudo original (10.26%, 16.25%, +0.0064, -0.0322) são citados dele: ele foi executado sem semente fixa.

**A Parte II também é registro congelado.** Os arquivos de preço das 56 séries e os arquivos de previsão por dia não
são distribuídos (as previsões contêm o preço observado ou permitem reconstruí-lo); os hashes deles estão na cadeia. O
que se distribui é o protocolo, o código, a cadeia de hash com os recibos de carimbo e as tabelas de resultado, das
quais os agregados citados acima são refeitos sem nenhum dado. Refazer as previsões exige os dados, obtidos pelo
leitor, e horas de processador (ver [`part2/README.md`](part2/README.md)).

## Integridade

Um hash de cadeia SHA-256 sela todo arquivo distribuído, exceto o artigo, as gravações do terminal, caches, os arquivos de preço de terceiros não distribuídos e os dois arquivos que registram o próprio selo (`EXCLUDED_FILES` em `make_provenance.py`), e nenhum link simbólico é seguido (`part2/repo` aponta de volta para a raiz do pacote). O hash
de cadeia desta versão está em [`output/hash-chain.md`](output/hash-chain.md).

```bash
python make_provenance.py --verify
```

A Parte II tem cadeia própria, escrita enquanto o experimento rodava: protocolo -> código -> previsões -> resultados ->
emenda, cada elo registrando o hash do anterior, cada um com um recibo OpenTimestamps. Os arquivos em `part2/` são byte
a byte os que receberam hash, e por isso mantêm os nomes em português e não são traduzidos.

```bash
cd part2/parte-ii
shasum -a 256 -c CADEIA-3-resultados.sha256 2>&1 | grep -v ': OK$'   # imprime só a exceção: avaliar.log não é distribuído (FAILED open or read)
shasum -a 256 -c CADEIA-4-emenda5.sha256      # protocolo vigente, a conferência de P5 e a conferência independente
shasum -a 256 -c CADEIA-5-numeros-texto.sha256 # os agregados que o artigo cita e o roteiro que os deriva
ots verify CADEIA-3-resultados.sha256.ots     # exige o cliente OpenTimestamps e um nó Bitcoin ou um explorador de blocos
```

## Estrutura

```text
README*.md              esta página em cinco idiomas
REPRODUCIBILITY.md      duas trilhas, dois selos, o que não pode ser reexecutado
run_all.py              ponto de entrada único (Trilha 1; --full acrescenta a Trilha 2)
make_provenance.py      cadeia SHA-256: --build grava o selo, --verify o confere
configs/run.json        protocolo, sementes, hashes dos dados
data/                   data/README.md e historical_bound.json (arquivos de preço não distribuídos; como obtê-los)
scripts/                pipeline, treino, estudo multi-semente, figuras, derivação da Trilha 1
tests/                  protocolo, funções de avaliação, resultados congelados, números do artigo, cadeia e números da Parte II
output/                 resultados congelados, tabelas, figuras, o selo
part2/                  Parte II, registro congelado: protocolo e emendas, código, cadeia de hash e recibos, tabelas
manifest/               SHA256SUMS.txt, SOURCE-2025.sha256
LICENSES/, NOTICE       licenças e avisos de terceiros
verify_paper_numbers.py confere os números impressos contra o texto do artigo
docs/                   referência do código congelado, decisões de arquitetura (adr/)
assets/                 arte do README desenhada por código (brand/), a marca do laboratório, gravações do terminal (demo/)
colab/                  notebook de replicação para o Google Colab
.github/                CI, CodeQL, Scorecard, Dependabot e requisitos fixados por hash
SECURITY.md             relato privado e prazos
CONTRIBUTING.md         o que é útil contribuir
REUSE.toml              mapa de licenças dos arquivos que não levam cabeçalho
```

## Autor

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

Carlos Ulisses Flores · Codex Hash Research Laboratory, Codex Hash Ltda., Brasil ·
[ORCID 0000-0002-6034-7765](https://orcid.org/0000-0002-6034-7765) · [ulissesflores.com](https://ulissesflores.com) ·
[Lattes](https://lattes.cnpq.br/6905246706890561)

## Citação

```bibtex
@software{flores_lstm_asset_prediction_sharpe_decoupling,
  author  = {Flores, Carlos Ulisses},
  title   = {Accuracy without economic edge: anatomy of an LSTM price forecaster audited against the random walk},
  year    = {2026},
  version = {1.0.1},
  doi     = {10.5281/zenodo.25532860},
  url     = {https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling}
}
```

Cite o DOI de conceito, que sempre resolve para a versão mais recente: https://doi.org/10.5281/zenodo.25532860. Veja também
[`CITATION.cff`](CITATION.cff).

## Licença

Código: Apache-2.0 ([`LICENSE`](LICENSE), [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). Texto, figuras e
resultados derivados dos cálculos do autor: CC BY 4.0 ([`LICENSES/CC-BY-4.0.txt`](LICENSES/CC-BY-4.0.txt)). A série do BTC
tem rótulo CC0 no Kaggle, mas a origem (CoinMarketCap) proíbe a redistribuição, e os dados da MSFT seguem os termos do provedor: nenhuma das séries é distribuída; os poucos preços que permanecem em `output/` e no código (valores isolados e figuras raster)
não são cobertos pela CC BY 4.0 (veja [`NOTICE`](NOTICE) e [`data/README.md`](data/README.md)).

A marca do laboratório (`assets/brand/lab-lockup-*.png`) não é coberta por nenhuma das duas licenças (veja [`NOTICE`](NOTICE)).

## Referências-âncora

- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of
  Forecasting*, 22(4), 679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*,
  13(3), 253-263. https://doi.org/10.1080/07350015.1995.10524599
- Pesaran, M. H. & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business &
  Economic Statistics*, 10(4), 461-465. https://doi.org/10.1080/07350015.1992.10509922
- Hewamalage, H., Ackermann, K. & Bergmeir, C. (2023). Forecast evaluation for data scientists: common pitfalls and best
  practices. *Data Mining and Knowledge Discovery*, 37(2), 788-832. https://doi.org/10.1007/s10618-022-00894-5
- Giacomini, R. & White, H. (2006). Tests of conditional predictive ability. *Econometrica*, 74(6), 1545-1578.
  https://doi.org/10.1111/j.1468-0262.2006.00718.x
- Makridakis, S. et al. (2025). The M6 forecasting competition: bridging the gap between forecasting and investment
  decisions. *International Journal of Forecasting*, 41(4), 1315-1354. https://doi.org/10.1016/j.ijforecast.2024.11.002

## Nota de correção

2026-12-22. A página 36 do artigo imprime 945, 858 e 7363 na conferência que conta todos os dias; as contagens certas são 785, 749 e 6265. As conclusões se mantêm, com maioria menor. Veja [`ERRATA.md`](ERRATA.md).
