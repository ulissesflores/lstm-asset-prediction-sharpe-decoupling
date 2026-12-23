<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-es-dark.svg">
  <img src="assets/brand/banner-es-light.svg" width="100%" alt="Precisión sin ventaja económica. En unidades de precio, la LSTM pierde frente al precio de ayer en todos los activos probados.">
</picture>

<h3>Anatomía de un pronosticador LSTM de precios auditado contra el paseo aleatorio: la precisión del pronóstico no se convirtió en retorno ajustado por riesgo</h3>

![License: Apache-2.0 (code)](https://img.shields.io/badge/code-Apache--2.0-blue)
![License: CC BY 4.0 (text, figures, results)](https://img.shields.io/badge/text%20%26%20results-CC%20BY%204.0-lightgrey)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![verify](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml/badge.svg)](https://github.com/ulissesflores/lstm-asset-prediction-sharpe-decoupling/actions/workflows/ci.yml)
[![REUSE compliant](https://img.shields.io/badge/REUSE-compliant-green.svg)](REUSE.toml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18547/badge)](https://www.bestpractices.dev/projects/18547)

[English](README.md) · [Português (Brasil)](README.pt-BR.md) · **Español** · [Italiano](README.it.md) · [עברית](README.he.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/findings-es-dark.svg">
  <img src="assets/brand/findings-es-light.svg" width="100%" alt="Cuatro hallazgos. En unidades de precio, el MAPE de la LSTM es 10,51% frente a 3,31% del paseo aleatorio en BTC y 10,04% frente a 1,40% en MSFT. El intervalo del 95% del Sharpe diario de la estrategia long-short ejecutada contiene cero en los dos activos, y con 25 puntos básicos de costos el retorno acumulado es -49,8% y -32,1%. En la unidad normalizada BTC tiene el menor MAPE en 16 de 20 semillas (p = 0,007), en unidades de precio en 9 de 20 (p = 0,26). En la Parte II la red pierde frente al paseo aleatorio en las 56 series.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo/replicate-dark.gif">
  <img src="assets/demo/replicate-light.gif" width="100%" alt="Grabación de la terminal: make_provenance.py --verify comprueba el hash de la cadena de los archivos distribuidos, luego run_all.py comprueba los resultados congelados entre sí, ejecuta las pruebas que fijan los números publicados y termina con provenance verified.">
</picture>
<p align="center"><sub>Ejecución real, grabada con <a href="https://github.com/charmbracelet/vhs">vhs</a> desde los guiones de <a href="assets/demo/">assets/demo/</a> después del sello final.</sub></p>

> [!IMPORTANT]
> Una LSTM que pronosticó el precio diario de Bitcoin y de Microsoft se reejecutó y se midió en unidades de precio frente
> a una regla que repite el precio de ayer, el paseo aleatorio. La red pierde en ambos: en Bitcoin su MAPE es 10.51%
> frente a 3.31%. Después de los costos, la estrategia long-short basada en ella pierde dinero en ambos activos. El estudio de caso original, del
> mismo autor, había medido los errores sobre valores normalizados, no sobre precios.
>
> La Parte II repite la prueba con otros datos, bajo un protocolo fijado, según el registro del autor, antes de la ejecución: la red pierde frente al
> paseo aleatorio en las 56 series de tipos de cambio y de criptoactivos, y ninguno de los otros pronosticadores lo supera
> de forma significativa en la prueba principal.

## El artículo

El artículo detrás de este repositorio (en portugués, con resumen en inglés) se distribuye en [`docs/paper/`](docs/paper/) (PDF y DOCX), con el DOI de su propio registro: https://doi.org/10.5281/zenodo.25532922. Todo
número de dos o más dígitos citado en esta página (salvo algunas constantes declaradas, como la página 36 y el año 2006, y ciertas categorías textuales que la extracción omite; comprobado como conjunto, no fila a fila) figura, con la expresión del artefacto que lo calcula, en [`tests/test_paper_numbers.py`](tests/test_paper_numbers.py) y [`tests/test_paper_numbers_part2.py`](tests/test_paper_numbers_part2.py), que los comprueban frente a los artefactos congelados (se omiten las comprobaciones que exigen los datos no distribuidos); `python verify_paper_numbers.py --paper RUTA` busca en el Markdown del artículo, que no se distribuye, los números de tabla listados, sin comprobar signo ni contexto. Las figuras llevan etiquetas en portugués, como en el
artículo.

| Edición | Estado |
|---|---|
| Portugués (Brasil), original: *Acurácia sem vantagem econômica: anatomia de um previsor LSTM auditado contra o passeio aleatório* | Final; PDF y DOCX en `docs/paper/`, DOI https://doi.org/10.5281/zenodo.25532922 |
| Inglés, español, italiano, hebreo | Ninguna edición en esos idiomas forma parte de este paquete |

## Qué aporta este trabajo

1. **Una reejecución determinista con toda la cadena expuesta.** El pipeline del estudio original (siete indicadores
   técnicos, ventanas de 10 días, una capa LSTM, una simulación de estrategia) se reejecuta sobre datos congelados con
   semilla fija, y cada predicción se conserva, de modo que todo número reportado puede rederivarse de las predicciones
   congeladas sin TensorFlow por quien tenga los datos de precios y el archivo de predicciones (salvo los hashes de los datos, el límite de fidelidad y, para MSFT, el MASE canónico, los conteos de filas y las fechas, que vienen del archivo congelado; el resumen de varias semillas sale de la tabla por semilla `output/tables/multiseed_metrics.csv`, que sí se distribuye); los datos y las predicciones no se distribuyen, así que en este repositorio los números son
   evidencia congelada (véase "Congelado, no rederivable por terceros").
2. **Las capas de evaluación que el estudio original omitió, sobre las mismas predicciones.** Métricas en unidades de
   precio, la referencia del paseo aleatorio con MASE, la prueba de Diebold-Mariano con varianza robusta a la
   autocorrelación, la prueba direccional de Pesaran-Timmermann, costos de transacción, intervalos de Sharpe por block
   bootstrap y un estudio de estabilidad con 20 semillas.
3. **Una anatomía medida de la distancia entre precisión y retorno.** En esta reejecución, la unidad del MAPE por sí sola
   invierte el orden entre los dos activos; el estudio original leyó su orden normalizado como "criptoactivo más
   predecible que una acción blue-chip", y los MAPE exactos en precio de ese orden histórico no se recuperan sin sus vectores de predicción, que no están disponibles; suponiendo los mismos precios de prueba y el mismo mínimo de entrenamiento, los MAPE normalizados archivados implican que Bitcoin también tenía el menor MAPE en precio. El artículo lo presenta como una instancia de un principio ya formalizado en la literatura de evaluación de
   pronósticos, no como un principio nuevo; la contribución es confirmatoria y una autoauditoría.
4. **Una segunda prueba bajo reglas fijadas antes de ejecutar (Parte II).** Un protocolo con criterio de decisión para cinco de
   las seis afirmaciones (la sexta es una medida) recibió hash y sello externo de fecha (el registro de la ejecución, `part2/parte-ii/saida/execucao.jsonl.gz`, anota el inicio de la ejecución después del sello según su propio reloj; el registro declara esas horas por sí mismo y no prueba por sí solo que la ejecución viniera después del sello), y
   después se ejecutó en 56 series. El registro congelado (protocolo con sus enmiendas fechadas, código, cadena de
   hash, tablas de resultados) está en [`part2/`](part2/README.md).

## De un vistazo

| Elemento | Valor |
|---|---|
| Activos | BTC-USD (Kaggle, fuente CoinMarketCap) y MSFT (Yahoo Finance mediante `yfinance`, precios ajustados) |
| Muestra | 1890 observaciones diarias pareadas de 2014-01-02 a 2021-07-06; 1870 tras el calentamiento de los indicadores |
| Partición | 70/30 en el tiempo: 1309 para entrenamiento, 551 predicciones de 2019-04-30 a 2021-07-06 |
| Modelo | LSTM(64) + Dense(1), ventana de 10 días, 20 épocas, lote 16, Adam, MSE |
| Semillas | 42 para la ejecución principal; 20 semillas (1 a 20) para el estudio de estabilidad |
| Referencia | paseo aleatorio: el cierre de ayer como pronóstico de hoy |
| Incertidumbre | 10000 remuestreos bootstrap, bloques circulares de 20 días, intervalos del 95% |
| Costos | 0, 10 y 25 puntos básicos por unidad de rotación |
| Parte II: series | 56 series diarias: 10 tipos de cambio contra el real brasileño (Banco Central do Brasil, PTAX), 37 contra el euro (Banco Central Europeo) y 9 criptoactivos (el conjunto de Kaggle de la Parte I) |
| Parte II: esquema | ventana móvil: cada pliegue entrena con las 500 observaciones anteriores y pronostica cada uno de los 21 días siguientes un paso adelante (el último pliegue de casi todas las series es más corto) (la red no se reentrena dentro del pliegue), con el escalador ajustado solo en la ventana de entrenamiento del pliegue; 12802 pliegues, 268143 días pronosticados |
| Parte II: pronosticadores | paseo aleatorio, deriva, ARIMA, suavizado exponencial, Theta, NLinear, la LSTM de la Parte I con sus hiperparámetros originales (LSTM de nivel) y la misma LSTM con objetivo en retorno logarítmico; las LSTM se ejecutan con cinco semillas y se usa la mediana de los pronósticos |
| Parte II: prueba principal | por serie, diferencia media del error absoluto escalado (el error absoluto sobre la variación absoluta diaria media en la ventana de entrenamiento del pliegue) frente al paseo aleatorio sobre su error estándar de largo plazo (Newey-West), bilateral al 5%, corrección de Holm sobre las 56 series; en ventana móvil es la prueba incondicional de Giacomini y White (2006) |

## Inicio rápido

```bash
python -m pip install -r requirements.txt pytest   # Python 3.11 o más nuevo; no hace falta TensorFlow
python run_all.py                                  # Vía 1: integridad -> resultados derivados -> pruebas -> sello
```

Final esperado de la salida:

```text
derivation verified
...
provenance verified: <chain hash> (<n> files)
```

Vía 2 (reentrenamiento, lenta) requiere TensorFlow y los archivos originales de precios y atributos de al menos un
activo, que no se distribuyen: `python run_all.py --full`. Lo que prueba cada vía, y lo que no
puede reejecutarse, está en [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (en inglés).

Sin instalar nada: [`colab/replication.ipynb`](colab/replication.ipynb) ([abrir en Colab](https://colab.research.google.com/github/ulissesflores/lstm-asset-prediction-sharpe-decoupling/blob/main/colab/replication.ipynb)) clona el repositorio, instala los requisitos fijados por hash y ejecuta la Vía 1, con los mismos límites (no se distribuyen datos de precios).

## Resultados

Todos los valores provienen de la ejecución congelada (semilla 42) salvo indicación; periodo de prueba, unidades de
precio.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/results-es-dark.svg">
  <img src="assets/brand/results-es-light.svg" width="100%" alt="MAPE en unidades de precio, LSTM frente al paseo aleatorio: BTC 10,51% y 3,31%; MSFT 10,04% y 1,40%.">
</picture>

**Error frente al paseo aleatorio (550 días comunes; el MASE canónico de la LSTM usa sus 551).** El MASE canónico se lee frente al valor del propio paseo aleatorio
(6.73 y 4.09), no frente a 1; la razón de los errores absolutos medios superior a 1 significa perder frente al paseo aleatorio.

| Métrica | BTC LSTM | BTC paseo aleatorio | MSFT LSTM | MSFT paseo aleatorio |
|---|---|---|---|---|
| MAPE en precio (%) | 10.51 | 3.31 | 10.04 | 1.40 |
| RMSE en precio (US$) | 7649 | 1270 | 27.18 | 3.57 |
| MAE en precio (US$) | 3678 | 676 | 20.88 | 2.47 |
| MASE, canónico (denominador del entrenamiento) | 36.6 | 6.73 | 34.6 | 4.09 |
| Error absoluto medio frente al paseo aleatorio (denominador de la prueba) | 5.44 | 1 (referencia) | 8.46 | 1 (referencia) |

La prueba de Diebold-Mariano con varianza de Newey-West (12 y 20 rezagos) rechaza la igualdad de precisión a favor del
paseo aleatorio en toda combinación de pérdida (cuadrática o porcentual) y activo: z de al menos 2.155, p inferior a 0.05.

**La unidad de la métrica.** MAPE (%) de las mismas 551 predicciones en dos unidades.

| | Estudio original (normalizado) | Reejecución, normalizado | Reejecución, precio | 20 semillas, normalizado | 20 semillas, precio |
|---|---|---|---|---|---|
| BTC | 10.26 | 10.59 | 10.49 | 12.24 ± 1.26 | 12.13 ± 1.25 |
| MSFT | 16.25 | 11.79 | 10.03 | 13.70 ± 2.10 | 11.63 ± 1.78 |

En la unidad normalizada BTC tiene el MAPE más bajo en 16 de 20 semillas (prueba t pareada, p = 0.007), el orden que el
estudio original encontró contraintuitivo. En unidades de precio BTC es menor en 9 de 20 semillas (p = 0.26, sin diferencia detectable en esta muestra), de modo que
el orden se invierte en 7 de esas 16 semillas, como en la semilla 42. Las predicciones del estudio original no se conservaron, pero sus MAPE normalizados archivados acotan su MAPE en precio
(análisis adicional, `scripts/historical_bound.py`): entre 9.8% y 10.3% en BTC y entre 11.9% y 14.5% en MSFT, si la ejecución
original usó los mismos precios de prueba y el mismo mínimo del escalador. BTC queda por debajo de MSFT en precio, así que la
unidad no explica el orden que el estudio original leyó.

![Figura 1: MAPE por semilla de entrenamiento en las dos unidades](output/figures/fig1_scale_artifact.png)

**Dirección.** Precisión direccional simétrica (signo del cambio previsto frente al signo del cambio real): 49.5% para
BTC (Pesaran-Timmermann p = 0.65) y 47.3% para MSFT (p = 0.069), frente a 53.1% y 55.8% de la regla trivial "siempre al
alza".

**Estrategias.** Sharpe diario (tasa libre de riesgo cero) con intervalo del 95% por block bootstrap, y retorno acumulado
en el periodo de prueba. La long-short es la que ejecutó el código original; la long-cash es la que describía el texto
original.

| Estrategia | Sharpe | Intervalo del 95% | Retorno, 0 bps | Retorno, 25 bps |
|---|---|---|---|---|
| BTC long-short (ejecutada) | +0.018 | [-0.078, +0.101] | -17.1% | -49.8% |
| BTC long-cash (descrita) | +0.129 | [+0.055, +0.199] | +531.7% | +399.8% |
| BTC buy-and-hold | +0.094 | [+0.011, +0.184] | +539.8% | +538.2% |
| MSFT long-short (ejecutada) | -0.008 | [-0.136, +0.108] | -19.5% | -32.1% |
| MSFT long-cash (descrita) | +0.069 | [+0.014, +0.112] | +30.5% | +23.5% |
| MSFT buy-and-hold | +0.078 | [+0.018, +0.159] | +118.1% | +117.6% |

El Sharpe de la long-cash en BTC es mayor que el del buy-and-hold, pero la diferencia pareada no es significativa en
ninguno de los activos (BTC +0.036, intervalo [-0.045, +0.109]; MSFT -0.009, intervalo [-0.126, +0.083]), y la estrategia
está invertida solo en una fracción de los días (36.9% en BTC, 2.7% en MSFT).

![Retorno acumulado de las estrategias](output/figures/fig5_cumulative_strategies.png)

**Dos mecanismos.** El pronóstico acompaña el cierre anterior con un rezago modesto (correlación con el cierre de ayer 0.9794 frente
a 0.9778 con el de hoy, en BTC) y, fuera del rango que el escalador vio en el entrenamiento, colapsa en nivel: en el
máximo de BTC del 2021-04-13 (US$ 63503) el modelo predijo US$ 35814, un error de -43.6%.

### Parte II: 56 series bajo reglas fijadas antes de ejecutar

El protocolo fijó seis afirmaciones, cinco con el criterio que las confirmaría y una (P6) como medida, en un documento congelado antes de la ejecución (según el registro del autor). C marca una
comprobación, que depende poco o nada de la habilidad de los modelos (solo *w* sale únicamente de los precios; C1 y C3 comparan magnitudes con los errores de los pronósticos, y el recuento empírico de C2 clasifica las comparaciones por esos errores, aunque C2 en sí es una identidad algebraica); P marca una predicción, que
depende de una salida de modelo que, según el registro del autor, nadie había visto; P6 es la excepción, una medición solo con precios que ya se había visto. En lo que sigue, *w* es el factor por el que la unidad
normalizada multiplica el error porcentual de un día (el precio dividido por su distancia al mínimo de la ventana de
entrenamiento; depende solo de los precios), ρ es la razón entre el MAPE normalizado y el MAPE en precio de una serie en los mismos días elegibles (valor normalizado por encima de 0.01; las filas de MAPE en precio de abajo usan todos los días),
*S* = 1 - MAE del pronosticador / MAE del paseo aleatorio (cero o menos significa que el pronosticador no gana), y *B*
es el sesgo relativo medio de nivel.

| Afirmación | Criterio para confirmar | Resultado | Veredicto |
|---|---|---|---|
| C1. La razón ρ de la LSTM de nivel sigue la mediana de *w*, calculada solo con precios (53 series del estrato «libre»: razón máximo/mínimo de al menos 1.10, que incluye USDT/USD) | correlación de rangos de al menos 0.90 | 0.97, intervalo del 95% [0.94, 0.97] | confirma |
| C2. La condición de discordancia clasifica todos los pares | todos los pares | 12320 de 12320 | identidad, verificada en el código |
| C3. Dentro de cada clase, el error en precio de la LSTM de nivel sigue al del paseo aleatorio | correlación de rangos de al menos 0.80 en las tres clases | 0.77, 0.99, 0.68 | no concluyente |
| P4. La LSTM de nivel no le gana al paseo aleatorio en ninguna serie | *S* igual a cero o menor en las 56 | ninguna serie con *S* positivo | confirma |
| P5. Con el escalador reajustado en cada pliegue, el colapso de nivel en BTC disminuye | *B* por debajo de 0.0366 en valor absoluto y *S* por encima de -4.4425 | 0.0017 y -1.03 (las 551 fechas de prueba de la Parte I); 0.0028 y -1.20 (los 799 días naturales del mismo intervalo) | confirma |
| P6. En ventana móvil la regla sobre valores normalizados pequeños excluye parte de los días | medida, sin criterio | mediana de 3.7% de los días | informada |

En C3 las tres correlaciones son, en orden, las del cambio contra el real, del cambio contra el euro y de los
criptoactivos. En P5 el programa de evaluación aplicó el criterio a los 799 días naturales donde el texto del protocolo
decía las 551 fechas de prueba de la Parte I; las dos lecturas cumplen el criterio y la diferencia está registrada como
enmienda.

**El factor de la unidad por clase de activo** (medianas entre las series de cada clase; descriptivo, fuera de las afirmaciones del protocolo).

| Magnitud | Contra el real | Contra el euro | Criptoactivos |
|---|---|---|---|
| Series | 10 | 37 | 9 |
| Factor *w*, mediana dentro de cada serie, ventana móvil | 5.91 | 12.89 | 1.49 |
| Factor *w*, media dentro de cada serie en los días por encima del mínimo de entrenamiento, corte único 70/30 | 1.34 | 3.88 | 1.01 |
| Días excluidos por la regla, valor normalizado hasta 0.01 (%) | 4.08 | 4.04 | 2.07 |
| Paseo aleatorio: MAPE en precio (%) | 0.70 | 0.39 | 3.83 |
| Paseo aleatorio: MAPE normalizado (%) | 8.03 | 8.05 | 6.88 |
| Paseo aleatorio: razón ρ | 11.70 | 21.72 | 1.70 |
| LSTM de nivel: MAPE en precio (%) | 1.20 | 0.65 | 9.25 |
| LSTM de nivel: MAPE normalizado (%) | 13.41 | 13.58 | 16.45 |
| LSTM de nivel: razón ρ | 11.12 | 21.19 | 1.80 |
| LSTM de nivel: ganancia *S* | -0.72 | -0.70 | -1.26 |

Solo con el paseo aleatorio, la unidad normalizada hace de los criptoactivos la clase de menor error, cuando en precio su error es
de cinco a diez veces el de los tipos de cambio. En los ocho pronosticadores, 7357 de las 12320 comparaciones entre dos
series quedan ordenadas por la unidad normalizada de modo opuesto al precio: 944 de los 1540 pares con el paseo
aleatorio y 859 con la LSTM de nivel. La regla que excluye los días con valor normalizado de hasta 0.01 retira una mediana del 3.7% de los días (cerca del 19.1% en la serie con más), y 51 de las 56 series tienen al menos un día así. Contando todos los días en que el precio difiere del mínimo de la ventana, las mismas comparaciones dan 785 de los 1540 pares con el paseo aleatorio, 749 con la LSTM de nivel y 6265 de las 12320: 51.0% de los pares con el paseo aleatorio, 48.6% con la LSTM de nivel y 50.9% de todas las comparaciones, frente a 61%, 56% y 60% con la regla del protocolo: la inversión sigue siendo una mayoría escasa en el agregado y cae por debajo de la mitad para la LSTM de nivel.

**Los siete pronosticadores frente al paseo aleatorio** (prueba principal después de la corrección de Holm sobre las 56
series; "en contra" cuando la pérdida media del pronosticador es la mayor).

| Pronosticador | Ganancia *S*, mediana | Series con *S* positivo | Rechazos en contra | Rechazos a favor | Series en el conjunto de confianza de modelos |
|---|---|---|---|---|---|
| Deriva | -0.0013 | 4 | 4 | 0 | 39 |
| ARIMA | -0.0062 | 2 | 13 | 0 | 27 |
| Suavizado exponencial | -0.0014 | 6 | 1 | 0 | 45 |
| Theta | -0.0008 | 15 | 2 | 0 | 45 |
| NLinear | -0.0168 | 1 | 49 | 0 | 6 |
| LSTM de nivel | -0.7195 | 0 | 56 | 0 | 3 |
| LSTM con objetivo en retorno logarítmico | -0.0406 | 0 | 50 | 0 | 8 |

La ganancia *S* de la LSTM de nivel va de -2.50 a -0.20. El conjunto de confianza de modelos (análisis secundario)
mantiene el paseo aleatorio en las 56 series. Dos análisis fuera de la prueba principal apuntan en sentido contrario y
se informan: la prueba de Clark-West, que el protocolo preveía solo para ARIMA, unilateral y sin corrección de Holm,
bajo otra hipótesis nula, rechaza a favor de ARIMA en 13 de las 56 series (quedaría una con la corrección de Holm: USDT/USD, una stablecoin); y
la sensibilidad con ventana expansiva tiene un rechazo a favor de un pronosticador (deriva, lira turca contra el euro).
La corrección de Harvey no cambia ninguna de las 392 decisiones de la prueba sin corrección.
## Qué se afirma y qué no

| Afirmado | No afirmado |
|---|---|
| En este caso las cifras de precisión originales provenían de una unidad normalizada, y en unidades de precio la LSTM es peor que el paseo aleatorio en todo activo y pérdida probados | Que el aprendizaje profundo no pueda aportar valor en finanzas: la literatura lo encuentra en cortes transversales de muchos activos y en datos del libro de órdenes, que este estudio no toca |
| En esta reejecución el orden entre activos se invierte con la unidad de la métrica | Que lo mismo valga para otros activos, otros periodos o un protocolo walk-forward: son dos activos, una partición fija 70/30 y una LSTM de una capa |
| La precisión direccional es indistinguible del azar y queda por debajo de la regla "siempre al alza"; el Sharpe de la estrategia ejecutada es indistinguible de cero | Que las razones de Sharpe estén corregidas por pruebas múltiples: no lo están; cuatro de los seis intervalos del Sharpe diario excluyen el cero por el lado positivo (long-cash y comprar y mantener, en los dos activos), lo que no sustenta afirmación de habilidad: la diferencia pareada frente a comprar y mantener contiene el cero en los dos activos |
| En la Parte II, en 56 series y bajo criterios escritos antes de ejecutar, la LSTM de nivel no le gana al paseo aleatorio en ninguna serie, y el factor por el que la unidad normalizada multiplica el error porcentual puede calcularse solo con precios | Que la LSTM de nivel sea lo mejor que esta arquitectura puede dar: se ejecuta con los hiperparámetros originales, sin ajuste; lo que se afirma es el desempeño histórico de estos pronósticos en estos períodos |
| El protocolo de la Parte II se congeló por hash y se ancló con un sello externo de fecha; el registro de la ejecución (`part2/parte-ii/saida/execucao.jsonl.gz`) anota el lanzamiento de la ejecución después, según su propio reloj | Que la Parte II sea un prerregistro en un registro público: es un protocolo fechado por hash, escrito después de que el autor viera los precios y antes de cualquier pronóstico, según el registro del autor. Los sellos muestran que el protocolo existía hasta el bloque de anclaje; no fechan el lanzamiento de la ejecución ni excluyen pronósticos anteriores, y el orden de los eslabones siguientes (código, pronósticos, resultados) descansa en el registro del autor |
| C1, C2 y P6 son comprobaciones y una medida, no predicciones | Que las series se eligieran a ciegas: la regla de admisión (longitud mínima, tamaño de la ventana, umbrales) se fijó después de ver el factor de la unidad calculado solo con precios |
| Todo número citado en esta página lo llevan los artefactos congelados; con los datos y las predicciones privados, `scripts/derive_results.py` rederiva la mayor parte de los resultados de la Parte I; `part2/parte-ii/numeros_texto.py` reescribe los agregados de la Parte II del artículo a partir de las tablas de resultados distribuidas y del registro de P5, y `tests/test_errata_numbers.py` calcula los recuentos con todos los días; las cifras del estudio original son constantes del código, y los límites históricos los calcula `scripts/historical_bound.py` a partir de las predicciones archivadas y se guardan en `data/historical_bound.json`; en una copia limpia todos se cargan de los resultados congelados | Que esto sea una recomendación de inversión, o que los costos aquí (lineales, 10 a 25 bps) sean los de algún mercado real |

**Congelado, no rederivable por terceros.** Las dos series: los archivos de precios de BTC y de MSFT son datos del
proveedor y no están en este repositorio (BTC: los términos de CoinMarketCap prohíben la redistribución, y la etiqueta CC0 del
listado de Kaggle no lo subsana; MSFT: Yahoo Finance), y los precios ajustados cambian con el tiempo (véase
[`data/README.md`](data/README.md), que explica cómo obtener el archivo de BTC). Los archivos de predicciones
(`output/predictions.npz` y su parte de BTC `output/predictions_btc.npz`) tampoco se distribuyen, porque guardan el cierre
del periodo de prueba. El costo es directo: sin descargar los datos, un tercero no recalcula los números de ninguno de los
dos activos. Lo que sostiene una copia limpia es la integridad de los archivos distribuidos y la coherencia interna de los
resultados congelados; `derive_results.py` imprime `[carried] BTC block` y `[carried] MSFT block`, y las pruebas que
necesitan los archivos ausentes se omiten, cada una nombrando el archivo. Quien obtenga los datos (hashes en
`data/README.md`) y el archivo completo (hash en `data/README.md`; colocado en `output/predictions.npz`) recupera la
rederivación de los resultados de la Parte I (los hashes, la desviación de fidelidad, los metadatos de la muestra de MSFT y el MASE canónico se copian, no se recalculan). Cuatro figuras se distribuyen solo en PNG, y permanecen algunos precios aislados, declarados en
[`NOTICE`](NOTICE) y `data/README.md`. Los números del estudio original (10.26%, 16.25%, +0.0064, -0.0322) se citan de él:
se ejecutó sin semilla fija.

**La Parte II también es registro congelado.** Los archivos de precios de las 56 series y los archivos de pronóstico
por día no se distribuyen (los pronósticos contienen el precio observado o permiten reconstruirlo); sus hashes están en
la cadena. Lo que se distribuye es el protocolo, el código, la cadena de hash con sus recibos de sello de tiempo y las
tablas de resultados, a partir de las cuales los agregados citados arriba se rehacen sin ningún dato. Volver a ejecutar
los pronósticos exige los datos, obtenidos por el lector, y horas de procesador (ver [`part2/README.md`](part2/README.md)).

## Integridad

Un hash de cadena SHA-256 sella cada archivo distribuido, excepto el artículo, las grabaciones de la terminal, las cachés, los archivos de precios de terceros no distribuidos y los dos archivos que registran el propio sello (`EXCLUDED_FILES` en `make_provenance.py`), y no se sigue ningún enlace simbólico (`part2/repo` apunta de vuelta a la raíz del paquete). El
hash de cadena de esta versión está en [`output/hash-chain.md`](output/hash-chain.md).

```bash
python make_provenance.py --verify
```

La Parte II lleva su propia cadena, escrita mientras el experimento se ejecutaba: protocolo -> código -> pronósticos ->
resultados -> enmienda, cada eslabón registrando el hash del anterior, cada uno con un recibo OpenTimestamps. Los
archivos de `part2/` son byte a byte los que recibieron hash, y por eso conservan sus nombres en portugués y no se
traducen.

```bash
cd part2/parte-ii
shasum -a 256 -c CADEIA-3-resultados.sha256 2>&1 | grep -v ': OK$'   # imprime solo la excepción: avaliar.log no se distribuye (FAILED open or read)
shasum -a 256 -c CADEIA-4-emenda5.sha256      # protocolo vigente, la comprobación de P5 y la comprobación independiente
shasum -a 256 -c CADEIA-5-numeros-texto.sha256 # los agregados que cita el artículo y el guion que los deriva
ots verify CADEIA-3-resultados.sha256.ots     # requiere el cliente OpenTimestamps y un nodo Bitcoin o un explorador de bloques
```

## Estructura

```text
README*.md              esta página en cinco idiomas
REPRODUCIBILITY.md      dos vías, dos sellos, lo que no puede reejecutarse
run_all.py              punto de entrada único (Vía 1; --full añade la Vía 2)
make_provenance.py      cadena SHA-256: --build escribe el sello, --verify lo comprueba
configs/run.json        protocolo, semillas, hashes de los datos
data/                   data/README.md e historical_bound.json (archivos de precios no distribuidos; cómo obtenerlos)
scripts/                pipeline, entrenamiento, estudio multisemilla, figuras, derivación de la Vía 1
tests/                  protocolo, funciones de evaluación, resultados congelados, números del artículo, cadena y números de la Parte II
output/                 resultados congelados, tablas, figuras, el sello
part2/                  Parte II, registro congelado: protocolo y enmiendas, código, cadena de hash y recibos, tablas
manifest/               SHA256SUMS.txt, SOURCE-2025.sha256
LICENSES/, NOTICE       licencias y avisos de terceros
verify_paper_numbers.py comprueba los números impresos contra el texto del artículo
docs/                   referencia del código congelado, decisiones de arquitectura (adr/)
assets/                 arte del README dibujada por código (brand/), la marca del laboratorio, grabaciones de terminal (demo/)
colab/                  cuaderno de replicación para Google Colab
.github/                CI, CodeQL, Scorecard, Dependabot y requisitos fijados por hash
SECURITY.md             reporte privado y plazos
CONTRIBUTING.md         qué contribuciones son útiles
REUSE.toml              mapa de licencias de los archivos que no llevan cabecera
```

## Autor

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lab-lockup-dark.png">
  <img src="assets/brand/lab-lockup-light.png" width="300" alt="Codex Hash Research Laboratory">
</picture>

Carlos Ulisses Flores · Codex Hash Research Laboratory, Codex Hash Ltda., Brasil ·
[ORCID 0000-0002-6034-7765](https://orcid.org/0000-0002-6034-7765) · [ulissesflores.com](https://ulissesflores.com) ·
[Lattes](https://lattes.cnpq.br/6905246706890561)

## Cita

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

Cite el DOI de concepto, que siempre apunta a la versión más reciente: https://doi.org/10.5281/zenodo.25532860. Véase también
[`CITATION.cff`](CITATION.cff).

## Licencia

Código: Apache-2.0 ([`LICENSE`](LICENSE), [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). Texto, figuras y
resultados derivados de los cálculos del autor: CC BY 4.0 ([`LICENSES/CC-BY-4.0.txt`](LICENSES/CC-BY-4.0.txt)). La serie
de BTC tiene la etiqueta CC0 en Kaggle, pero su origen (CoinMarketCap) prohíbe la redistribución, y los datos de MSFT siguen los términos del proveedor: ninguna de las dos series se distribuye; los pocos precios que permanecen en `output/` y en el código (valores aislados y figuras raster) no están cubiertos por CC BY 4.0 (véase
[`NOTICE`](NOTICE) y [`data/README.md`](data/README.md)).

La marca del laboratorio (`assets/brand/lab-lockup-*.png`) no está cubierta por ninguna de las dos licencias (véase [`NOTICE`](NOTICE)).

## Referencias ancla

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

## Nota de corrección

2026-12-22. La página 36 del artículo imprime 945, 858 y 7363 en la comprobación que cuenta todos los días; los recuentos correctos son 785, 749 y 6265. Las conclusiones se mantienen, con una mayoría menor. Véase [`ERRATA.md`](ERRATA.md).
