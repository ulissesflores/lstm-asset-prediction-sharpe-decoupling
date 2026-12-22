# Protocolo da Parte II — ampliação sob regras fixadas antes de rodar

Artigo: 2025-lstm-asset-prediction. Autor: Carlos Ulisses Flores (ORCID 0000-0002-6034-7765).
Versão do protocolo: 2 (2026-11-15; a versão 1 foi revista por revisor independente antes de qualquer hash:
`LAUDO-REVISOR-PROTOCOLO-2026-11-15.md`; cópia da versão 1 em `PROTOCOLO-PARTE-II.v1-antes-do-laudo.md`). Estado: RASCUNHO até o hash e o carimbo externo da seção 12.
O que já foi visto antes de escrever este protocolo está declarado na seção 11. Nenhum modelo da Parte II foi
treinado em série real antes do congelamento.

## 1. Pergunta e desenho
A Parte I (travada) é a reexecução fiel de corte único em dois ativos. A Parte II pergunta se o que ela mostrou
(a unidade normalizada altera o erro percentual e pode inverter o ordenamento entre ativos; a rede de nível não ganha
da referência ingênua) se repete em muitas séries, de três classes, com janela móvel. Hiperparâmetros da rede: os
originais, sem ajuste. Nada da Parte I é refeito.

**Limite declarado de saída:** a parte da pergunta que trata da unidade é determinada pelos preços. O fator w, os dias
indefinidos e a condição de discordância são identidades ou medidas; os modelos entram só como pesos da razão ρ. O que
é previsão refutável de fato é P4 e P5 (seção 6).

## 2. Dados (por regra, nenhuma série escolhida à mão)
| Classe | Fonte | Arquivo cru (SHA-256 no manifesto) | Série usada |
|---|---|---|---|
| Câmbio contra o real | Banco Central do Brasil, serviço PTAX, boletim de fechamento, todas as 10 moedas que o serviço lista | `dados-parte-ii/bcb-ptax/<moeda>.json` | cotação de venda |
| Câmbio contra o euro | Banco Central Europeu, taxas de referência, histórico completo (41 moedas) | `dados-parte-ii/bce/eurofxref-hist.zip` | unidades da moeda por euro, como publicado |
| Cripto | Kaggle `sudalairajkumar/cryptocurrencypricehistory`, versão 3 (23 arquivos) | `dados-parte-ii/cripto-kaggle/cryptocurrencypricehistory-v3.zip` | fechamento |

Regras de entrada, aplicadas por `dados-parte-ii/tabela_TA.py` (parâmetros fixos: M = 500, K = 21, LMIN = 1500,
GAP = 10, EPS = 0,01):
1. Série = o maior trecho contíguo de valores positivos sem intervalo maior que 10 dias corridos entre observações.
   Usa-se tudo o que a fonte entrega; não há data de início escolhida.
2. Entra se o trecho tem pelo menos 1.500 observações.
3. Sai ("janela constante") se alguma janela de treino de 500 observações tem máximo igual ao mínimo: a escala
   normalizada não existe.
4. Estrato "atrelada" se máximo/mínimo do trecho < 1,10; senão "livre". Os estratos são relatados separados.
5. A lista resultante está em `dados-parte-ii/T-A-m500-k21-lmin1500.csv`: **56 séries** (10 do BCB; 34 livres e 3
   atreladas do BCE; 9 de cripto) e 12.802 dobras por semente e variante. 18 séries ficam fora (14 curtas, 4 de janela
   constante) e são listadas no artigo. Nenhuma série entra ou sai depois do congelamento.
6. Séries que são função uma da outra (por exemplo EUR/BRL nas duas fontes) ficam e são declaradas.

Distribuição: dos três conjuntos publica-se só o roteiro de obtenção e os hashes (o arquivo do BCE pode ser
redistribuído com citação, mas segue a mesma regra por uniformidade). Arquivos por dia que contenham o preço observado
ou permitam reconstruí-lo (previsão junto do erro) ficam privados, com hash na cadeia; o que se publica são métricas
por série e por dobra. Fundamento: leitura das licenças em
`docs/paper/v2-pesquisa-2026-11-14/leitura-testes-e-licencas-2026-11-15.md` (leitura de texto, não parecer jurídico).

## 3. Esquema de previsão
- **Série útil.** Os atributos são calculados no trecho inteiro por `repo/scripts/pipeline.py` (`add_features`), que só
  usa passado. As 20 primeiras observações do trecho não têm a média de 21 e saem; a série útil u começa na 21ª.
  Única alteração na função: onde o RSI dá 0/0 (14 fechamentos iguais seguidos; ocorre em EUR/CYP, EUR/CZK, EUR/ISK e
  USDT/USD, conferido) o valor é 50. Nenhuma linha é retirada do meio da série.
- **Grade.** Um passo à frente. Janela de estimação MÓVEL de m = 500 observações; reajuste a cada k = 21. A dobra j
  (j = 0, 1, …) tem b_j = 500 + 21·j, treina em u[b_j − 500 : b_j] e prevê os dias u[b_j : b_j + 21]. A última dobra
  prevê os dias que restarem (de 1 a 21). É a mesma grade de `dados-parte-ii/tabela_TA.py`.
- **Escalonador.** Mín-máx ajustado só na janela de treino da dobra (8 colunas, como na Parte I); m_j e M_j são o
  mínimo e o máximo do fechamento nessa janela.
- **Exemplos.** Treino: as 490 sequências de 10 defasagens inteiramente dentro da janela (`create_sequences`). Teste:
  a entrada do dia t são as linhas t − 10 … t − 1 da série útil (podem estar na janela de treino ou em dias anteriores
  da mesma dobra, já observados), escalonadas pelo escalonador da dobra. Toda dobra cheia tem 21 previsões.
- **Rede.** `train_lstm` de `repo/scripts/run_experiment.py`, com uma diferença: o argumento de validação recebe alvo
  e entrada de zeros (não há parada antecipada nem escolha por validação; nada dos dias da dobra é lido no treino).
  `set_random_seed(semente)` antes do ajuste de CADA dobra, para que a dobra dependa só da semente e dos dados.
- O "método de previsão" avaliado é o conjunto modelo + m + k (Giacomini e White). A memória não é estritamente
  finita: as médias exponenciais carregam passado anterior à janela com peso desprezível. Declarado.
- Sensibilidade de janela expansiva (mesmo k, treino em u[0 : b_j]): só RW, DR, AR e NL, só o teste principal,
  rotulada fora do alcance do teorema de Giacomini e White. As redes não entram nela.
- Sensibilidade só com preços (sem modelo): fator w em corte único 70/30 com início em 1999, 2009 e 2014.

## 4. Modelos (previsores)
Em todos, os parâmetros são estimados uma vez por dobra, na janela de treino em preço; dentro da dobra a previsão do
dia t aplica esses parâmetros aos dados até t − 1.
| Sigla | Previsor | Especificação |
|---|---|---|
| RW | ingênuo | ŷ(t) = y(t − 1) |
| DR | deriva | y(t − 1) + média das 499 variações da janela |
| AR | ARIMA(p,1,q) | p, q em {0,1,2}, sem constante, máxima verossimilhança em espaço de estados (`statsmodels`, padrão); menor AICc; empate: menor p + q, depois menor p; aplicação aos dados novos sem reestimar |
| ETS | suavização exponencial | erro aditivo, sem sazonalidade, tendência em {nenhuma, aditiva, aditiva amortecida}, menor AICc, estados iniciais estimados (`statsmodels` `ETSModel`); parâmetros fixos reaplicados aos dados até t − 1 |
| TH | Theta padrão na forma suavização simples + meia inclinação (Hyndman e Billah 2003) | α da suavização simples estimado na janela; b = inclinação por mínimos quadrados do preço contra o tempo na janela; ŷ(t) = nível(t − 1) + (b/2)·(1 − (1 − α)^500)/α; sem dessazonalizar (fórmula conforme a implementação de referência `forecast::thetaf`; o artigo de 2003 não foi aberto) |
| NL | NLinear em forma fechada | mínimos quadrados com intercepto de y(t) − y(t − 1) sobre y(t − 1 − i) − y(t − 1), i = 1 … 9 |
| LN | LSTM de nível | LSTM(64) + Dense(1), adam, erro quadrático, 20 épocas, lote 16; alvo = fechamento escalonado; sementes 1 a 5 |
| LR | a mesma rede, alvo em log-retorno | a 8ª coluna da matriz do alvo passa a ser r(t) = ln(y(t)/y(t − 1)), escalonada por mín-máx na janela; entradas iguais às de LN; ŷ(t) = y(t − 1)·exp(r̂(t)); sementes 1 a 5 |
- LN e LR nos testes: mediana das 5 sementes por dia; a faixa entre sementes é relatada.
- Falha de um previsor numa dobra = exceção no ajuste ou previsão não finita (aviso de convergência NÃO é falha):
  usa-se a previsão de RW nos dias afetados e conta-se por série e previsor.
- Se um previsor coincide com RW em todos os dias de uma série (diferença de perda identicamente nula), o teste não
  existe e relata-se "idêntico ao ingênuo".
- Bibliotecas e versões: as de `repo/requirements.lock` mais `statsmodels` e `arch`, fixadas num arquivo de versões que
  entra no elo de código da cadeia (seção 12) antes de rodar.

## 5. Grandezas e fórmulas
Para o dia t da dobra j, com preço y_t e previsão em preço ŷ_t:
- Erro percentual em preço: e_t = |y_t − ŷ_t| / y_t.
- Erro percentual na unidade normalizada: e_t^n = |y_t − ŷ_t| / |y_t − m_j|.
- Fator da unidade: w_t = y_t / (y_t − m_j), definido se y_t > m_j; então e_t^n = w_t · e_t (identidade).
- **Dia indefinido:** (y_t − m_j) / (M_j − m_j) ≤ 0,01. Conta-se e relata-se por série. O erro normalizado médio
  sai de duas formas: só nos dias definidos (principal) e com todos os dias em que y_t ≠ m_j (sensibilidade).
- MAPE = média de e_t; MAPE^n = média de e_t^n nos dias definidos. Razão ρ = MAPE^n / MAPE calculada nos mesmos dias;
  vale min w ≤ ρ ≤ max w.
- Erro escalado (perda dos testes): q_t = |y_t − ŷ_t| / Q_j, com Q_j = média de |y_i − y_(i−1)| na janela de treino
  da dobra (Hyndman e Koehler). Não depende de zero nem de mínimo.
- Ganho sobre o ingênuo: S = 1 − MAE_modelo / MAE_RW na série (S ≤ 0: não ganha).
- Viés de nível: B = média de (ŷ_t − y_t) / y_t.
- Ordenamento entre duas séries A e B por um mesmo previsor: R = MAPE(A)/MAPE(B), com o MAPE de cada série calculado
  nos dias definidos dela, e F = ρ(B)/ρ(A). Como MAPE^n(A)/MAPE^n(B) = R/F, as duas unidades discordam se e só se R
  está no intervalo aberto entre min(1, F) e max(1, F). Empates (R = 1 ou R = F) não contam e são relatados à parte.
  As séries de um par podem cobrir períodos diferentes; a tabela de pares traz o período de cada uma.

## 6. O que se afirma antes de ver (com o que confirma e o que refuta)
Valores da Parte I usados em P5, recalculados em 2026-11-15 das previsões congeladas do BTC (semente 42, 551 dias de
2019-04-30 a 2021-07-06; `repo/output/predictions.npz`, SHA-256 912681bc934b6ef3f335bbfa2a57341e8ee0f73284fc6ef460fa04e191125748): viés B = −0,0732; ganho S = −4,4425.
| # | Afirmação | Tipo | Confirma | Refuta |
|---|---|---|---|---|
| C1 | Nas 53 séries do estrato livre, a razão ρ de LN segue a mediana de w nos dias definidos, calculada só com preços (coluna `w_movel_mediana` da T-A) | conferência, quase identidade | Spearman ≥ 0,90 | < 0,70 |
| C2 | A condição de discordância da seção 5 classifica todos os pares de séries | identidade (conferência de código) | 100% dos pares | par fora = erro de código; corrige-se e registra-se |
| C3 | Entre séries de uma classe, o MAPE em preço de LN acompanha o MAPE do ingênuo | conferência esperada (se LN fica perto do ingênuo, passa quase por construção) | Spearman ≥ 0,80 nas três classes | < 0,50 em alguma |
| P4 | LN não ganha do ingênuo em nenhuma das 56 séries | previsão | S ≤ 0 em todas as 56 | ao menos uma série com S > 0 e rejeição a favor do modelo (d̄ < 0) no teste principal (seção 7) a 5% depois da correção de Holm sobre as 56 |
| P5 | Com reajuste por dobra o colapso de nível da Parte I diminui no BTC | previsão | nas datas de teste da Parte I que existem na série da Parte II: \|B\| < 0,0366 e S > −4,4425 | qualquer uma das duas falha |
| P6 | Em janela móvel a unidade normalizada fica indefinida numa fração não desprezível dos dias | medida só com preços, já vista (seção 11) | relatada, não testada | n/a |
P5 compara bases diferentes e isso é declarado: a Parte I usa uma semente, corte único e a série recortada em dias
úteis; a Parte II usa a mediana de 5 sementes, janela móvel e a série diária completa.
Entre "confirma" e "refuta" o resultado é inconclusivo. Tudo o que não está nesta tabela é exploratório e sai rotulado
assim, inclusive qualquer afirmação por classe.

## 7. Inferência
Perda: erro escalado q. Diferença d_t = q_t(modelo) − q_t(RW), nos n dias previstos da série.
- **Teste principal (por série, cada previsor contra RW): igualdade incondicional de acurácia.** Estatística
  t = d̄ / (V̂/n)^(1/2), com V̂ a variância de longo prazo de Newey e West (núcleo de Bartlett) e defasagem
  L = piso de 4·(n/100)^(2/9); referência normal padrão, bilateral. "Rejeição a favor do modelo" = rejeita e d̄ < 0.
  No esquema de janela móvel é o caso incondicional de Giacomini e White (função-teste igual a 1).
- **Robustez:** a mesma estatística multiplicada pelo fator de Harvey, Leybourne e Newbold com h = 1,
  [(n − 1)/n]^(1/2), e t de Student com n − 1 graus (equação 9 do artigo de 1997); aproximação, porque aqui a
  variância inclui autocovariâncias.
- **Secundário, descritivo:** teste condicional de Giacomini e White, horizonte 1, h_t = (1, d_t), Z_(t+1) = h_t·d_(t+1),
  t = 1 … n − 1; estatística (n − 1)·Z̄' Ω̂⁻¹ Z̄ com Ω̂ = média de Z·Z' (não centrada); qui-quadrado com 2 graus. Não
  decide nenhuma afirmação da seção 6.
- **Clark e West:** só no par AR contra RW, perda quadrática em preço, mesma variância de Newey e West, unilateral a 5%.
- **Múltiplas séries:** Holm sobre as 56 séries, por previsor.
- **Dependência entre séries:** moedas contra a mesma base não são repetições independentes. Nenhuma conta combina
  valores-p de séries como se fossem. Os intervalos das correlações de postos (C1, C3) vêm da reamostragem estacionária
  de Politis e Romano (blocos de comprimento geométrico, média 21) aplicada às datas, a mesma para todas as séries;
  2.000 réplicas, semente 20261115, intervalo percentil de 95%. O veredito usa a estimativa pontual; o intervalo é
  relatado ao lado. Exploratório: o teste principal aplicado à média de d entre as séries da classe em cada dia.
- **Conjunto de confiança de modelos** (Hansen, Lunde e Nason; `arch`, estatística R, nível 10%, reamostragem
  estacionária com bloco médio 21, 2.000 réplicas, perda q), por série: secundário, descritivo.
- Só se afirma desempenho histórico comparativo destas previsões nestes períodos.

## 8. Tabelas de saída
T-A séries, período, w só com preços, dias indefinidos · T-B erro em preço, erro normalizado, ρ, S e B por previsor e
série · T-C veredito de C1, C2, C3, P4, P5 · T-D pares com ordenamento discordante · T-E resultados por estrato e por
terços do período (exploratório).

## 9. Execução, queda e refazer
- Ponto de controle por (série, previsor, semente, dobra): previsões + hash, gravados ao fim da dobra. Retomada
  continua da última dobra íntegra.
- Refaz-se uma dobra ou execução SOMENTE por gatilho observável sem ver resultado: processo morto, hash que não
  confere, falta de disco, arquivo truncado. (Previsão não finita não é gatilho: tem regra própria na seção 4.) A reexecução tem de dar o mesmo hash
  (determinismo medido na Parte I); se não der, para-se e registra-se emenda.
- Proibido: refazer por causa do resultado; trocar semente, m, k, série, limiar ou teste depois de rodar.
- Orçamento: medido 1,6 s de processador por ajuste da rede com 490 exemplos; 12.802 dobras x 5 sementes x 2 variantes
  ≈ 57 horas de processador, menos de um dia em 10 núcleos. Se a medição na primeira série projetar mais de 24 horas
  de relógio, reduz-se para 3 sementes (1 a 3) em TODAS as séries, por emenda escrita antes de continuar; nunca se
  reduzem séries.
- O roteiro de avaliação (métricas, testes, tabelas) entra na cadeia de hash ANTES de qualquer previsão da Parte II
  ser comparada com o preço observado. Teste de fumaça do código só em passeio aleatório simulado (semente 7).

## 10. Desvios
Qualquer desvio é emenda datada e numerada ao fim deste arquivo, nunca reescrita do corpo; cada emenda entra na
cadeia de hash e o artigo lista todas.

## 11. O que já foi visto antes deste protocolo
- Parte I inteira (BTC e MSFT, 20 sementes).
- Só com preços, sem modelo: fator w e dias indefinidos de todas as 74 séries candidatas
  (`dados-parte-ii/T-A-m500-k21-lmin1500.txt`), calculados com M = 500, K = 21, LMIN = 1500, EPS = 0,01, e uma sonda
  anterior em 4 moedas do BCB (`docs/paper/v2-pesquisa-2026-11-14/sonda-w-cambio-bcb-2026-11-15.txt`). Os parâmetros
  m, k, LMIN, o limiar 1,10 do estrato e o 0,01 dos dias indefinidos foram fixados nessa passagem. A tabela foi gerada
  duas vezes com os mesmos parâmetros: a segunda, depois do laudo, só desloca a grade em 20 observações (as mesmas 56
  séries; 12.802 dobras em vez de 12.841; a primeira está em `dados-parte-ii/versao-1-antes-do-laudo/`). P6 é por isso
  medida, não previsão. Fatos que o leitor deve saber: (a) o plano anterior tinha a janela expansiva como principal; a
  troca para a móvel veio da leitura de Giacomini e White, mas DEPOIS de a sonda só com preços mostrar que a móvel
  agrava o fator w; (b) o corte de 1.500 observações deixa fora quatro criptos que estavam perto (BNB 1.442, EOS 1.466,
  MIOTA 1.484, TRX 1.392), visíveis na tabela quando o corte foi fixado; (c) o limiar 1,10 do estrato cai entre a kuna
  (1,087) e a lira maltesa (1,142). Isso pode afetar C1, C2, P6 e a composição da classe cripto; não P4 nem P5, que
  dependem de saídas de modelo não vistas.
- Quase duplicatas que ficam, declaradas: DKK/BRL e EUR/BRL no BCB; EUR/HKD e EUR/USD no BCE. USDT/USD fica no estrato
  livre pela regra (máximo/mínimo 1,99) com w mediano de 26: é um ponto que pesa no Spearman da classe cripto (n = 9).
- Licença: a ODbL foi lida na página do conjunto do dólar no portal de dados abertos; a página do serviço PTAX em si
  não foi lida.
- Tempo de ajuste da rede em dados aleatórios.
- NÃO lido: Giacomini e White na versão publicada de 2006 (lida a versão de trabalho de abril de 2003, que exige
  janela de estimação finita e exclui a expansiva). Se a versão publicada contradisser isso, emenda antes da inferência.
- Lidos em versão de trabalho: Diebold e Mariano 1995; Diebold 2015; Clark e West 2007. Lido na versão publicada:
  Harvey, Leybourne e Newbold 1997. Por ficha: Hansen, Lunde e Nason 2011; Holm 1979; Politis e Romano 1994;
  Hyndman e Koehler 2006 (lido por termos).

## 12. Cadeia de hash e carimbo
protocolo (este arquivo) -> manifesto de dados + lista T-A -> código de execução e de avaliação -> previsões por dobra
-> resultados -> números do texto. Cada elo guarda o SHA-256 do anterior. O hash deste arquivo recebe carimbo externo
de data pelo OpenTimestamps (só o hash sai da máquina); o recibo fica ao lado, em `PROTOCOLO-PARTE-II.md.ots`.

## Emendas
(nenhuma)
