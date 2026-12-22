# Errata to the article (DOI 10.5281/zenodo.25532922)

Dated 2026-12-22, for version 1.0.1 of this package. The article PDF and DOCX in `docs/paper/` are not changed: the
record is public and carries its own DOI. This file states what is wrong, the right value, how to recompute it and the
effect on the conclusions. The Portuguese text follows the English one.

## 1. Page 36: the check "with every predicted day" (Section 6.1)

**Printed:** "As contagens usam o MAPE só nos dias com valor normalizado acima de 0,01; com todos os dias previstos são
945 e 858 pares (referência e rede) e 7.363 comparações."

**What the numbers are.** 945, 858 and 7,363 are the counts of pairs of series whose order differs between the price
MAPE over *all* days (column `mape` of `part2/parte-ii/saida/resultados/T-B-metricas.csv`) and the normalized MAPE
over the days above the 0.01 threshold (`mape_n_def`). That mixes two samples; it is not the check the sentence
describes.

**Right values.** Counting every day on which the price differs from the window minimum, in both the price MAPE and
the normalized MAPE (`mape_n_sens` and its ratio `rho_sens`), the pairs ordered opposite by the two units are
**785** of 1,540 with the random walk, **749** of 1,540 with the level LSTM and **6,265** of 12,320 over the eight
forecasters (51.0%, 48.6% and 50.9%). The count is recomputed in `tests/test_errata_numbers.py`.

**What is not affected.** The primary counts of the same paragraph, 944 (61%), 859 (56%) and 7,357 (60%), and the
identity of C2 (12,320 of 12,320 comparisons classified) agree with the distributed result tables, as do the numbers
that the tests of this package list (`verify_paper_numbers.py`; it does not check numbers that no test lists).

**Effect on the conclusions.** No conclusion, the title or the abstract changes. One statement does weaken: the
article presents the check as showing that the counts hardly move when all days are counted, and they do move, from
about 60% to about 51% of the comparisons. The reversal of the order of the series by the normalized unit is a clear majority
under the protocol's rule (days above 0.01: 61%, 56% and 60%) and a bare majority under the wider sample (51.0% with the
random walk and 50.9% overall), and slightly below half for the level LSTM (48.6%). The finding that the normalized
unit reverses the ranking of series for a large share of the pairs stands under both samples; the size of the
majority depends on the rule that excludes days. The README states this next to the counts.

## 2. Clarification, page 44: "vale para qualquer conjunto de séries"

C2 is an algebraic identity of the condition of Section 4.5 that holds when the ratios involved are defined and
positive. The code skips non-finite ratios and treats ties separately (`part2/parte-ii/avaliar.py`, lines 291 to
297). In the 12,320 comparisons actually made, every one satisfies the conditions, so the reported 12,320 of 12,320 is
exact; the sentence should read "for any set of series with defined, positive ratios".

---

# Errata do artigo (DOI 10.5281/zenodo.25532922)

Datada de 22/12/2026, para a versão 1.0.1 deste pacote. O PDF e o DOCX do artigo em `docs/paper/` não foram alterados:
o registro é público e tem DOI próprio. Este arquivo diz o que está errado, o valor certo, como recalcular e o efeito
nas conclusões.

## 1. Página 36: a verificação "com todos os dias previstos" (Seção 6.1)

**Impresso:** "As contagens usam o MAPE só nos dias com valor normalizado acima de 0,01; com todos os dias previstos são
945 e 858 pares (referência e rede) e 7.363 comparações."

**O que são esses números.** 945, 858 e 7.363 contam os pares de séries cuja ordem difere entre o MAPE em preço sobre
*todos* os dias (coluna `mape` de `part2/parte-ii/saida/resultados/T-B-metricas.csv`) e o MAPE normalizado sobre os dias
acima do limiar de 0,01 (`mape_n_def`). Isso mistura duas amostras; não é a verificação que a frase descreve.

**Valores certos.** Contando todo dia em que o preço difere do mínimo da janela, tanto no MAPE em preço quanto no
normalizado (`mape_n_sens` e sua razão `rho_sens`), os pares ordenados de modo oposto pelas duas unidades são **785** de
1.540 com a referência ingênua, **749** de 1.540 com a LSTM de nível e **6.265** de 12.320 nos oito previsores (51,0%,
48,6% e 50,9%). A contagem é recalculada em `tests/test_errata_numbers.py`.

**O que não muda.** As contagens principais do mesmo parágrafo, 944 (61%), 859 (56%) e 7.357 (60%), e a identidade da C2
(12.320 de 12.320 comparações classificadas) conferem com as tabelas de resultados distribuídas, assim como os números
que os testes deste pacote listam (`verify_paper_numbers.py`; ele não confere números que nenhum teste lista).

**Efeito nas conclusões.** Nenhuma conclusão, o título ou o resumo mudam. Uma afirmação enfraquece: o artigo apresenta a
verificação como se mostrasse que as contagens quase não se movem quando se contam todos os dias, e elas se movem, de
cerca de 60% para cerca de 51% das comparações. A inversão da ordem das séries pela unidade normalizada é maioria folgada
pela regra do protocolo (dias acima de 0,01: 61%, 56% e 60%) e maioria magra na amostra ampla (51,0% com a referência
ingênua e 50,9% no total), e fica um pouco abaixo da metade para a LSTM de nível (48,6%). O achado de que a unidade
normalizada inverte a ordem das séries para uma fatia grande dos pares se mantém nas duas amostras; o tamanho da
maioria depende da regra que exclui dias. O README diz isso junto das contagens.

## 2. Esclarecimento, página 44: "vale para qualquer conjunto de séries"

A C2 é uma identidade algébrica da condição da Seção 4.5 que vale quando as razões envolvidas são definidas e positivas.
O código ignora razões não finitas e trata os empates à parte (`part2/parte-ii/avaliar.py`, linhas 291 a 297). Nas
12.320 comparações feitas, todas satisfazem as condições, então o 12.320 de 12.320 relatado é exato; a frase deveria
dizer "para qualquer conjunto de séries com razões definidas e positivas".
