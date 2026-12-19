"""El mismo dato como tablero y como decisión: contratación directa en las alcaldías.

Datos: los agregados que publica el observatorio de contratación pública
(github.com/Forero25/observatorio-secop-datos, CC BY-SA 4.0, a partir de SECOP II).

- El tablero ordena las alcaldías por su porcentaje de contratación directa. Arriba quedan
  municipios con muy pocos contratos: un 100 % con 4 contratos dice poco.
- La decisión es otra: «solo podemos revisar 20 alcaldías este año, ¿cuáles?». Para eso:
  1. Se encoge cada porcentaje hacia el de sus pares según cuántos contratos tiene (Bayes
     empírico con una beta ajustada a las alcaldías del año).
  2. Se prioriza por contratos directos por encima de lo típico: contratos × (porcentaje
     encogido − mediana). Eso combina qué tan atípico es con cuánto está en juego.
- Validación: ¿cuál de las dos listas se sostiene al año siguiente? Una lista que cambia por
  completo cada año no sirve para planear revisiones. Se mide para cada par de años con datos
  suficientes y para listas de 10, 20 y 50 alcaldías.
- Embudo: el porcentaje de cada alcaldía contra su número de contratos, con la banda que produciría
  el puro azar alrededor de la mediana. Los puntos no llevan nombre.

Son señales estadísticas para orientar una revisión, no acusaciones. El ensayo no nombra
municipios.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

RAIZ = pathlib.Path(__file__).resolve().parent.parent
CACHE = RAIZ / "data" / "observatorio"
SALIDA = RAIZ / "publicado"
ORIGEN = "https://github.com/Forero25/observatorio-secop-datos/releases/download/datos/"
ARCHIVOS = ["hechos_contratos.csv", "entidad.csv", "modalidad.csv", "territorio.csv", "serie_mensual.csv"]
REVISIONES = 20
MIN_CONTRATOS_AJUSTE = 30


def pedir(url: str, intentos: int = 4, espera: float = 10) -> bytes:
    """Bytes de la URL; reintenta cortes de red, 5xx y 429, pero no un 404 (el archivo no está en el release)."""
    for i in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if (e.code < 500 and e.code != 429) or i == intentos - 1:
                raise
            print(f"reintento {i + 1} ({e.code}): {url}", file=sys.stderr)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == intentos - 1:
                raise
            print(f"reintento {i + 1} ({e}): {url}", file=sys.stderr)
        time.sleep(espera * (i + 1))
    raise AssertionError("inalcanzable")


def bajar(pedir=pedir) -> None:
    """Copia local de los CSV del observatorio. Cada archivo se escribe en temporal y se renombra solo si llegó con
    encabezado y al menos una fila: antes se escribía directo, y un corte a mitad de la descarga dejaba un CSV
    truncado que, como ya existía, nunca se volvía a pedir."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for f in ARCHIVOS:
        if (CACHE / f).exists():
            continue
        contenido = pedir(ORIGEN + f)
        lineas = contenido.decode("utf-8", "replace").strip().splitlines()
        if len(lineas) < 2 or "," not in lineas[0]:
            raise SystemExit(f"{f}: no llegó como CSV con filas desde el release del observatorio")
        temporal = CACHE / (f + ".parcial")
        temporal.write_bytes(contenido)
        temporal.replace(CACHE / f)


def alcaldias_por_anio() -> pd.DataFrame:
    h = pd.read_csv(CACHE / "hechos_contratos.csv")
    h = h.merge(pd.read_csv(CACHE / "entidad.csv"), on="id_entidad").merge(pd.read_csv(CACHE / "modalidad.csv"), on="id_modalidad")
    h = h[h["clase_entidad"] == "Alcaldía"].copy()
    h["anio"] = h["fecha"].str[:4].astype(int)
    h["directos"] = np.where(h["seleccion"] == "Contratación directa", h["contratos"], 0)
    g = h.groupby(["anio", "id_territorio"], as_index=False)[["contratos", "directos"]].sum()
    g["pct"] = g["directos"] / g["contratos"]
    return g


def ultimo_anio_completo(serie: pd.DataFrame) -> int:
    """El último año cuyo diciembre ya cerró, según la marca `completo` que el observatorio pone a cada mes.

    Antes se tomaba el año del último mes con datos si ese mes era diciembre; desde el 1 de diciembre de 2026 eso
    daba 2026, con diciembre a medias.
    """
    cerrado = serie["completo"].astype(str).str.lower() == "true"
    f = pd.to_datetime(serie.loc[cerrado, "fecha"])
    return int(f[f.dt.month == 12].max().year)


def ajustar_beta(directos: np.ndarray, contratos: np.ndarray) -> tuple[float, float]:
    """Máxima verosimilitud de una beta-binomial: la distribución del porcentaje entre alcaldías."""
    def nll(t):
        a, b = np.exp(t)
        return -np.sum(special.betaln(directos + a, contratos - directos + b) - special.betaln(a, b))
    r = optimize.minimize(nll, x0=np.log([4.0, 1.0]), method="Nelder-Mead")
    return tuple(np.exp(r.x))


def priorizar(anio: pd.DataFrame) -> pd.DataFrame:
    base = anio[anio["contratos"] >= MIN_CONTRATOS_AJUSTE]
    a, b = ajustar_beta(base["directos"].to_numpy(), base["contratos"].to_numpy())
    mediana = float(base["pct"].median())
    t = anio.copy()
    t["pct_encogido"] = (t["directos"] + a) / (t["contratos"] + a + b)
    t["exceso"] = t["contratos"] * (t["pct_encogido"] - mediana)
    t["rank_tablero"] = t["pct"].rank(ascending=False, method="first")
    t["rank_decision"] = t["exceso"].rank(ascending=False, method="first")
    t.attrs.update({"a": a, "b": b, "mediana": mediana})
    return t


def main() -> None:
    bajar()
    g = alcaldias_por_anio()
    anio = ultimo_anio_completo(pd.read_csv(CACHE / "serie_mensual.csv"))
    t = priorizar(g[g["anio"] == anio])
    prev = priorizar(g[g["anio"] == anio - 1])

    tab = t.nsmallest(REVISIONES, "rank_tablero")
    dec = t.nsmallest(REVISIONES, "rank_decision")
    total_exceso = t.loc[t["exceso"] > 0, "exceso"].sum()

    # ¿Se sostiene la lista al año siguiente? De los 20 del año anterior que siguen con datos,
    # cuántos vuelven a quedar entre los 20 de este año.
    def persistencia(col):
        top_prev = set(prev.nsmallest(REVISIONES, col)["id_territorio"])
        top_act = set(t.nsmallest(REVISIONES, col)["id_territorio"])
        return len(top_prev & top_act)

    ambos = t.merge(prev, on="id_territorio", suffixes=("", "_prev"))
    resumen = {
        "fuente": "Observatorio de contratación pública (SECOP II, datos.gov.co), CC BY-SA 4.0",
        "anio": anio, "alcaldias": int(len(t)), "contratos": int(t["contratos"].sum()),
        "mediana_pct_directa": round(t.attrs["mediana"], 4),
        "beta": {"a": round(t.attrs["a"], 3), "b": round(t.attrs["b"], 3), "contratos_equivalentes": round(t.attrs["a"] + t.attrs["b"], 1)},
        "tablero": {
            "min_contratos_top": int(tab["contratos"].min()), "mediana_contratos_top": float(tab["contratos"].median()),
            "con_menos_de_30_contratos": int((tab["contratos"] < MIN_CONTRATOS_AJUSTE).sum()),
            "con_100_pct": int((tab["pct"] == 1).sum()),
            "contratos_cubiertos": int(tab["contratos"].sum()),
            "exceso_cubierto": round(float(tab["exceso"].clip(lower=0).sum() / total_exceso), 4),
        },
        "decision": {
            "min_contratos_top": int(dec["contratos"].min()), "mediana_contratos_top": float(dec["contratos"].median()),
            "con_menos_de_30_contratos": int((dec["contratos"] < MIN_CONTRATOS_AJUSTE).sum()),
            "pct_mediano_top": round(float(dec["pct"].median()), 4),
            "con_100_pct": int((dec["pct"] == 1).sum()),
            "contratos_cubiertos": int(dec["contratos"].sum()),
            "exceso_cubierto": round(float(dec["exceso"].clip(lower=0).sum() / total_exceso), 4),
        },
        "en_ambas_listas": int(len(set(tab["id_territorio"]) & set(dec["id_territorio"]))),
        "persistencia_un_anio": {"tablero": persistencia("rank_tablero"), "decision": persistencia("rank_decision"), "de": REVISIONES},
        "correlacion_entre_anios": {
            "pct_crudo": round(float(ambos[["pct", "pct_prev"]].corr(method="spearman").iloc[0, 1]), 3),
            "pct_encogido": round(float(ambos[["pct_encogido", "pct_encogido_prev"]].corr(method="spearman").iloc[0, 1]), 3),
            "alcaldias_en_ambos_anios": int(len(ambos)),
        },
    }
    # Persistencia en todos los pares de años con al menos 100 alcaldías en ambos.
    historica = []
    for y in sorted(g["anio"].unique()):
        if y > anio or y - 1 not in set(g["anio"]):
            continue
        a_, p_ = g[g["anio"] == y], g[g["anio"] == y - 1]
        if len(a_) < 100 or len(p_) < 100:
            continue
        ta, tp = priorizar(a_), priorizar(p_)
        fila = {"anio": int(y)}
        for col, k in (("rank_tablero", "tablero"), ("rank_decision", "decision")):
            fila[k] = len(set(tp.nsmallest(REVISIONES, col)["id_territorio"]) & set(ta.nsmallest(REVISIONES, col)["id_territorio"]))
        historica.append(fila)

    # Sensibilidad al tamaño de la lista.
    sensibilidad = []
    for n in (10, 20, 50):
        f = {"revisiones": n}
        for col, k in (("rank_tablero", "tablero"), ("rank_decision", "decision")):
            top = t.nsmallest(n, col)
            f[k] = {"exceso_cubierto": round(float(top["exceso"].clip(lower=0).sum() / total_exceso), 4),
                    "persisten": len(set(prev.nsmallest(n, col)["id_territorio"]) & set(top["id_territorio"]))}
        sensibilidad.append(f)

    # Embudo: puntos anónimos y la banda del 90 % del puro azar (binomial con la mediana) según el tamaño.
    en_tab, en_dec = set(tab["id_territorio"]), set(dec["id_territorio"])
    puntos = [{"contratos": int(r.contratos), "pct": round(float(r.pct), 4),
               "lista": "ambas" if r.id_territorio in en_tab and r.id_territorio in en_dec else "tablero" if r.id_territorio in en_tab else "decision" if r.id_territorio in en_dec else ""}
              for r in t.itertuples()]
    med = t.attrs["mediana"]
    banda = [{"contratos": int(n), "bajo": round(float(stats.binom.ppf(0.05, n, med) / n), 4), "alto": round(float(stats.binom.ppf(0.95, n, med) / n), 4)}
             for n in np.unique(np.round(np.logspace(0, np.log10(t["contratos"].max()), 40)).astype(int))]
    fuera_banda = float(np.mean([(p["pct"] < stats.binom.ppf(0.05, p["contratos"], med) / p["contratos"]) or (p["pct"] > stats.binom.ppf(0.95, p["contratos"], med) / p["contratos"]) for p in puntos]))

    # Ejemplo de encogimiento con dos alcaldías hipotéticas.
    a, b = t.attrs["a"], t.attrs["b"]
    ejemplo = [{"directos": d_, "contratos": n_, "pct": round(d_ / n_, 4), "pct_encogido": round((d_ + a) / (n_ + a + b), 4)} for d_, n_ in ((3, 3), (1900, 2000))]

    resumen.update({"persistencia_historica": historica, "sensibilidad_tamano": sensibilidad,
                    "embudo": {"puntos": puntos, "banda90_azar": banda, "parte_fuera_de_la_banda": round(fuera_banda, 4)},
                    "ejemplo_encogimiento": ejemplo})
    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "tablero_decision.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in resumen.items() if k != 'embudo'}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
