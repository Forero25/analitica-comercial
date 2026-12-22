import numpy as np
import pandas as pd

from src import lead_scoring as ls


def test_captura_dentro_de_cada_mes():
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0])
    puntaje = np.array([0.9, 0.1, 0.2, 0.3, 0.1, 0.8, 0.9, 0.2])
    grupo = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    r = ls.captura(y, puntaje, grupo, 0.25)        # una llamada por mes
    assert r["llamadas"] == 2 and r["ventas"] == 1 and np.isclose(r["parte_de_las_ventas"], 1 / 3)
    r = ls.captura(y, puntaje, grupo, 0.5)         # dos llamadas por mes
    assert r["ventas"] == 2


def test_auc_por_mes_ignora_meses_sin_variacion():
    y = np.array([1, 0, 1, 1])
    p = np.array([0.9, 0.1, 0.5, 0.4])
    g = np.array([1, 1, 2, 2])                     # el mes 2 solo tiene compras: no cuenta
    assert ls.auc_por_mes(y, p, g) == 1.0


def test_division_temporal_no_se_cruza():
    d = ls.cargar()
    tr, ca, te = ls.dividir(d)
    assert tr["orden"].max() < ca["orden"].min() and ca["orden"].max() < te["orden"].min()
    assert len(tr) + len(ca) + len(te) == len(d) == 41188
    assert "duration" not in ls.NUMERICAS + ls.CATEGORICAS


def _leads_sinteticos(n=3000, semilla=0):
    rng = np.random.default_rng(semilla)
    d = pd.DataFrame({c: rng.choice(["a", "b", "c"], n) for c in ls.CATEGORICAS})
    d["poutcome"] = rng.choice(["success", "failure", "nonexistent"], n, p=[0.1, 0.3, 0.6])
    d["age"] = rng.integers(20, 70, n)
    d["intentos_previos"] = rng.poisson(1.5, n)
    d["contactado_antes"] = (d.poutcome != "nonexistent").astype(int)
    d["previous"] = d.contactado_antes * rng.integers(1, 4, n)
    logit = -2.5 + 2.5 * (d.poutcome == "success") - 0.4 * d.intentos_previos
    d["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return d


def test_razones_nombran_lo_que_empuja_el_puntaje():
    d = _leads_sinteticos()
    m = ls.logistica().fit(d[ls.CATEGORICAS + ls.NUMERICAS], d.y)
    cols = ls.CATEGORICAS + ls.NUMERICAS
    bueno = d[(d.poutcome == "success") & (d.intentos_previos == 0)].head(1)[cols]
    r = ls.razones(m, bueno)
    assert r[0] == "campaña anterior: compró" and "pocas llamadas en esta campaña" in r and len(r) <= 3
    assert len(ls.razones(m, bueno, k=1)) == 1


def test_intervalo_de_captura_contiene_la_estimacion():
    d = _leads_sinteticos(semilla=1)
    ruido = np.random.default_rng(1).normal(0, 0.01, len(d))  # puntaje continuo: sin empates que se rompan al azar
    y, g = d.y.to_numpy(), np.repeat(np.arange(10), 300)
    p = -d.intentos_previos.to_numpy() + 3.0 * (d.poutcome == "success").to_numpy() + ruido
    est = ls.captura(y, p, g, 0.2)["parte_de_las_ventas"]
    lo, hi = ls.ic_captura(y, p, g, 0.2, reps=300)
    assert 0 < lo < est < hi < 1
    assert ls.ic_captura(y, p, g, 0.2, reps=300) == [lo, hi]  # semilla fija
    assert lo > 0.2  # ordenar con la señal captura más que el 20 % que daría llamar al azar


def test_cargar_arma_los_26_meses_y_la_division_del_diseno():
    """El diseño del docstring sobre el archivo real: 41.188 llamadas en 26 meses de campaña; entrenan los 9 primeros
    (mayo de 2008 a abril de 2009), el décimo calibra y los 16 últimos (junio de 2009 a noviembre de 2010) son la prueba."""
    d = ls.cargar()
    assert len(d) == 41188 and d["mes_campana"].min() == 1 and d["mes_campana"].max() == 26
    assert (d["intentos_previos"] >= 0).all()
    assert ((d["pdays"] == 999) == (d["contactado_antes"] == 0)).all()
    tr, ca, te = ls.dividir(d)
    assert (tr.mes_campana.nunique(), ca.mes_campana.nunique(), te.mes_campana.nunique()) == (9, 1, 16)
    assert len(tr) + len(ca) + len(te) == len(d)
    assert (tr.month.iloc[0], tr.month.iloc[-1]) == ("may", "apr")
    assert (te.month.iloc[0], te.month.iloc[-1]) == ("jun", "nov")


def test_el_modelo_no_usa_variables_que_se_conocen_despues_o_son_iguales_en_el_mes():
    """`duration` solo se conoce después de llamar; el mes y las cinco macro son iguales para todos los leads de un mes."""
    usadas = set(ls.NUMERICAS + ls.CATEGORICAS)
    prohibidas = {"duration", "month", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", "y"}
    assert not usadas & prohibidas
    for f in (ls.logistica(), ls.boosting()):
        columnas = {c for _, _, cols in f[0].transformers for c in cols}
        assert columnas == usadas


def test_regresion_logistica_conserva_la_penalizacion():
    import warnings

    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = (X @ rng.normal(size=5) + rng.normal(size=400) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)   # C está depreciado desde scikit-learn 1.10
        ref = LogisticRegression(C=0.5, max_iter=3000).fit(X, y)
    m = ls.regresion_logistica(0.5, max_iter=3000).fit(X, y)
    assert np.allclose(m.coef_, ref.coef_) and np.allclose(m.intercept_, ref.intercept_)
    m_fuerte = ls.regresion_logistica(0.05, max_iter=3000).fit(X, y)
    assert np.abs(m_fuerte.coef_).sum() < np.abs(m.coef_).sum()    # más penalización, coeficientes más chicos
