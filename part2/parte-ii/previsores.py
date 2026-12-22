"""Os 8 previsores da secao 4 do protocolo (RW, DR, AR, ETS, TH, NL, LN, LR).

Parametros estimados uma vez por dobra na janela de treino; a previsao do dia t usa so dados ate t-1.
`prever` aplica a regra de falha: excecao ou previsao nao finita -> previsao do RW naqueles dias.
"""
import json
import warnings
from pathlib import Path

import numpy as np

from series import M  # janela de estimacao (500)
from pipeline import create_sequences, inverse_transform_close

PARTE_I = Path(__file__).resolve().parent.parent
CFG = json.loads((PARTE_I / "repo" / "configs" / "run.json").read_text(encoding="utf-8"))["protocol_faithful"]
# Secao 4: LSTM(64)+Dense(1), adam, erro quadratico, 20 epocas, lote 16, janela de 10 defasagens.
assert (CFG["optimizer"], CFG["loss"], CFG["epochs"], CFG["batch_size"], CFG["window"]) == ("adam", "mse", 20, 16, 10)
EPOCAS = CFG["epochs"]  # os testes reduzem; a execucao real usa 20
JAN = CFG["window"]
NOMES = ["RW", "DR", "AR", "ETS", "TH", "NL", "LN", "LR"]
REDES = ["LN", "LR"]
EXPANSIVA = ["RW", "DR", "AR", "NL"]


def fixar_threads() -> None:
    """TensorFlow com 1 thread (antes de qualquer operacao); chamar uma vez por processo."""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)


# ---------------------------------------------------------------- previsores classicos
# Convencao: y = Close da serie util inteira, ini = inicio da janela de treino, b = primeiro dia previsto,
# h = numero de dias da dobra; devolve h previsoes dos dias b .. b+h-1.

def _rw(y, ini, b, h):
    """Ingenuo: y(t-1)."""
    return y[b - 1:b + h - 1].copy()


def _dr(y, ini, b, h):
    """Deriva: y(t-1) + media das variacoes da janela (499 na movel)."""
    # AMBIGUO: na janela expansiva o protocolo nao diz quantas variacoes; usa-se a media de todas as da janela u[0:b].
    return y[b - 1:b + h - 1] + np.diff(y[ini:b]).mean()


def _um_passo_ets(modelo_cls, spec, y, ini, b, h, params):
    """Previsoes de um passo dos dias b..b+h-1 reaplicando `params` fixos aos dados y[ini : b+h-1]."""
    ext = y[ini:b + h - 1]
    res = modelo_cls(ext, **spec).smooth(params)
    n = b - ini
    return np.concatenate([np.asarray(res.fittedvalues)[n:], np.asarray(res.forecast(1))])


def _ar(y, ini, b, h):
    """ARIMA(p,1,q), p,q em {0,1,2}, sem constante, MLE em espaco de estados; menor AICc (empate: p+q, depois p)."""
    from statsmodels.tsa.arima.model import ARIMA
    jan = y[ini:b]
    cand = []
    for p in (0, 1, 2):
        for q in (0, 1, 2):
            # AMBIGUO: excecao no ajuste de UM candidato (p,q) e tratada como excecao do previsor na dobra
            # (a excecao sobe e a dobra inteira cai no RW); nao se descarta o candidato para seguir com os outros.
            r = ARIMA(jan, order=(p, 1, q), trend="n").fit()
            # AMBIGUO: empate de AICc = igualdade exata de ponto flutuante (o protocolo nao da tolerancia).
            cand.append(((r.aicc, p + q, p), r))
    chave, melhor = min(cand, key=lambda c: c[0])
    novo = melhor.apply(y[ini:b + h - 1], refit=False)  # parametros fixos, dados ate t-1
    return np.asarray(novo.get_prediction(start=b - ini, end=b - ini + h - 1).predicted_mean)


def _ets(y, ini, b, h):
    """ETS(A,N|A,N) com tendencia nenhuma/aditiva/aditiva amortecida; menor AICc; estados iniciais estimados."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    jan = y[ini:b]
    cand = []
    for tend, amort in ((None, False), ("add", False), ("add", True)):
        spec = dict(error="add", trend=tend, damped_trend=amort, initialization_method="estimated")
        r = ETSModel(jan, **spec).fit(disp=False)
        cand.append((r.aicc, spec, r.params))
    _, spec, params = min(cand, key=lambda c: c[0])
    return _um_passo_ets(ETSModel, spec, y, ini, b, h, params)


def _th(y, ini, b, h):
    """Theta = SES + meia inclinacao (thetaf): nivel(t-1) + (b/2)(1-(1-a)^500)/a."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    jan = y[ini:b]
    # AMBIGUO: o protocolo diz "alfa da suavizacao simples estimado na janela" sem dizer como; usa-se ETS(A,N,N)
    # do statsmodels (alfa e nivel inicial estimados por MLE), o mesmo ets(ANN) que o thetaf de referencia usa.
    spec = dict(error="add", trend=None, damped_trend=False, initialization_method="estimated")
    r = ETSModel(jan, **spec).fit(disp=False)
    a = float(r.params[0])
    inc = np.polyfit(np.arange(len(jan)), jan, 1)[0]  # inclinacao por minimos quadrados contra o tempo
    nivel = _um_passo_ets(ETSModel, spec, y, ini, b, h, r.params)
    return nivel + (inc / 2) * (1 - (1 - a) ** M) / a  # a = 0 -> divisao por zero -> nao finito -> falha


def _nl(y, ini, b, h):
    """NLinear fechado: MQO com intercepto de y(t)-y(t-1) sobre y(t-1-i)-y(t-1), i=1..9."""
    def linhas(ts):
        base = y[ts - 1]
        return np.column_stack([np.ones(len(ts))] + [y[ts - 1 - i] - base for i in range(1, 10)])
    ts = np.arange(ini + 10, b)  # 490 exemplos na janela movel
    beta = np.linalg.lstsq(linhas(ts), y[ts] - y[ts - 1], rcond=None)[0]
    td = np.arange(b, b + h)
    return y[td - 1] + linhas(td) @ beta


# ---------------------------------------------------------------- redes
def treinar_lstm(x_train, y_train, x_real, semente):
    """`train_lstm` da Parte I repetida linha a linha (Emenda 1), com duas diferencas.

    (1) a validacao recebe entrada e alvo de zeros (nada dos dias da dobra e lido no treino);
    (2) a previsao e feita DEPOIS do ajuste, sobre a entrada real dos dias da dobra.
    Acrescimo de higiene sem efeito numerico: clear_session antes do seed (centenas de modelos por processo).
    """
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(semente)
    tf.config.experimental.enable_op_determinism()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.LSTM(
                64, input_shape=(x_train.shape[1], x_train.shape[2]), return_sequences=False
            ),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=CFG["optimizer"], loss=CFG["loss"])
    model.fit(
        x_train,
        y_train,
        epochs=EPOCAS,
        batch_size=CFG["batch_size"],
        validation_data=(np.zeros_like(x_real), np.zeros(len(x_real))),
        verbose=0,
    )
    return model.predict(x_real, verbose=0).flatten().astype(float)


def _rede(X, ini, b, h, semente, log_retorno):
    """LN (alvo = fechamento escalonado) ou LR (alvo = log-retorno escalonado), uma semente."""
    from sklearn.preprocessing import MinMaxScaler
    jan = X[ini:b]
    esc = MinMaxScaler().fit(jan)  # 8 colunas, ajustado so na janela de treino
    js = esc.transform(jan)
    c = jan[:, -1]
    if log_retorno:
        r = np.log(c[1:] / c[:-1])
        # AMBIGUO: "escalonada por min-max na janela": usa-se o min e o max dos log-retornos que existem DENTRO da
        # janela (499 valores, t = 1..499), nao so dos 490 alvos de treino nem com o retorno que cruza o inicio.
        rmin, rmax = float(r.min()), float(r.max())
        if rmax == rmin:
            raise ValueError("log-retorno constante na janela")
        js[1:, -1] = (r - rmin) / (rmax - rmin)
        js[0, -1] = np.nan  # nunca usado: create_sequences le o alvo a partir da linha 10
    x_train, y_train = create_sequences(js, JAN)
    xs = esc.transform(X[b - JAN:b + h - 1])[:, :-1]  # so os atributos; o dia t da dobra nao entra
    x_real = np.stack([xs[i:i + JAN] for i in range(h)])
    p = treinar_lstm(x_train, y_train, x_real, semente)
    if log_retorno:
        return X[b - 1:b + h - 1, -1] * np.exp(p * (rmax - rmin) + rmin)
    return inverse_transform_close(esc, p)


# ---------------------------------------------------------------- interface
def prever(nome, X, b, h, semente=None, expansiva=False):
    """Previsoes (h,) em preco dos dias b..b+h-1 da serie util X, e vetor booleano de falha (h,).

    Falha = excecao ou previsao nao finita; nos dias afetados vale a previsao do RW (aviso de convergencia nao e falha).
    """
    y = X[:, -1]
    ini = 0 if expansiva else b - M
    rw = _rw(y, ini, b, h)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if nome in REDES:
                p = np.asarray(_rede(X, ini, b, h, semente, nome == "LR"), float)
            else:
                p = np.asarray(FUNCOES[nome](y, ini, b, h), float)
        if p.shape != (h,):
            raise ValueError("forma da previsao")
    except Exception:
        return rw, np.ones(h, bool)
    ruim = ~np.isfinite(p)
    return np.where(ruim, rw, p), ruim


FUNCOES = {"RW": _rw, "DR": _dr, "AR": _ar, "ETS": _ets, "TH": _th, "NL": _nl}
