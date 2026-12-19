import numpy as np
import pandas as pd

from src import tablero_decision as td


def test_la_beta_recupera_parametros_conocidos():
    rng = np.random.default_rng(1)
    p = rng.beta(8, 2, 400)
    n = rng.integers(50, 500, 400)
    d = rng.binomial(n, p)
    a, b = td.ajustar_beta(d, n)
    assert abs(a / (a + b) - 0.8) < 0.02 and 5 < a + b < 16


def test_un_municipio_pequeno_se_encoge_y_no_encabeza_la_decision():
    filas = [{"id_territorio": i, "contratos": 200, "directos": 160} for i in range(40)]
    filas += [{"id_territorio": 100, "contratos": 3, "directos": 3},          # 100 % con 3 contratos
              {"id_territorio": 101, "contratos": 3000, "directos": 2850}]    # 95 % con 3.000 contratos
    t = pd.DataFrame(filas)
    t["pct"] = t["directos"] / t["contratos"]
    r = td.priorizar(t).set_index("id_territorio")
    assert r.loc[100, "rank_tablero"] == 1                      # el tablero lo pone primero
    assert r.loc[100, "pct_encogido"] < 0.95                    # pero con 3 contratos se encoge
    assert r.loc[101, "rank_decision"] == 1                     # la decisión prioriza lo que está en juego


def test_el_encogimiento_mueve_mas_a_las_alcaldias_pequenas():
    a, b = 5.0, 1.5
    peq = (3 + a) / (3 + a + b)
    grande = (1900 + a) / (2000 + a + b)
    assert abs(peq - 1.0) > abs(grande - 0.95)


def test_alcaldias_por_anio_une_el_esquema_estrella_y_filtra_alcaldias(tmp_path, monkeypatch):
    # Copia sintética del esquema estrella del observatorio (solo conteos, sin contratistas).
    monkeypatch.setattr(td, "CACHE", tmp_path)
    pd.DataFrame({"id_entidad": [1, 2, 3], "clase_entidad": ["Alcaldía", "Alcaldía", "Gobernación"]}).to_csv(tmp_path / "entidad.csv", index=False)
    pd.DataFrame({"id_modalidad": [10, 11], "seleccion": ["Contratación directa", "Licitación pública"]}).to_csv(tmp_path / "modalidad.csv", index=False)
    pd.DataFrame({"fecha": ["2024-01-31", "2024-06-30", "2024-06-30", "2025-02-28", "2024-03-31"],
                  "id_entidad": [1, 1, 2, 1, 3], "id_modalidad": [10, 11, 10, 10, 10], "id_territorio": [5, 5, 7, 5, 5],
                  "contratos": [30, 10, 4, 8, 99]}).to_csv(tmp_path / "hechos_contratos.csv", index=False)
    g = td.alcaldias_por_anio().set_index(["anio", "id_territorio"])
    assert g.loc[(2024, 5)].tolist() == [40, 30, 0.75]   # la gobernación del mismo territorio no entra
    assert g.loc[(2024, 7)].tolist() == [4, 4, 1.0]
    assert g.loc[(2025, 5), "contratos"] == 8
    assert len(g) == 3


def test_priorizar_ajusta_con_las_alcaldias_grandes_y_el_exceso_tiene_signo():
    rng = np.random.default_rng(2)
    n = rng.integers(40, 400, 60)
    t = pd.DataFrame({"id_territorio": range(60), "contratos": n, "directos": rng.binomial(n, 0.7)})
    # Diez alcaldías con menos de 30 contratos, todas al 0 %: no deben mover la beta ni la mediana.
    t = pd.concat([t, pd.DataFrame({"id_territorio": range(100, 110), "contratos": 5, "directos": 0})], ignore_index=True)
    t["pct"] = t["directos"] / t["contratos"]
    r = td.priorizar(t)
    grandes = t[t.contratos >= td.MIN_CONTRATOS_AJUSTE]
    assert r.attrs["mediana"] == grandes["pct"].median()
    assert abs(r.attrs["a"] / (r.attrs["a"] + r.attrs["b"]) - 0.7) < 0.03
    # Exceso positivo arriba de la mediana (tras encoger), negativo abajo; los rankings son permutaciones.
    assert ((r.exceso > 0) == (r.pct_encogido > r.attrs["mediana"])).all()
    assert sorted(r.rank_tablero) == sorted(r.rank_decision) == list(range(1, 71))


def test_ultimo_anio_completo_no_toma_un_diciembre_a_medias():
    serie = pd.DataFrame({"fecha": ["2025-11-01", "2025-12-01", "2026-11-01", "2026-12-01"],
                          "completo": ["true", "true", "true", "false"]})
    assert td.ultimo_anio_completo(serie) == 2025
    serie.loc[3, "completo"] = "true"
    assert td.ultimo_anio_completo(serie) == 2026
    # pandas puede leer la columna como booleana
    assert td.ultimo_anio_completo(serie.assign(completo=[True, True, True, False])) == 2025


def test_bajar_guarda_cada_archivo_y_no_repite_los_que_ya_estan(tmp_path, monkeypatch):
    monkeypatch.setattr(td, "CACHE", tmp_path)
    (tmp_path / "entidad.csv").write_text("id_entidad,clase_entidad\n1,Alcaldía\n")
    pedidos = []
    td.bajar(pedir=lambda url: pedidos.append(url.rsplit("/", 1)[1]) or b"a,b\n1,2\n")
    assert pedidos == [f for f in td.ARCHIVOS if f != "entidad.csv"]
    assert (tmp_path / "hechos_contratos.csv").read_bytes() == b"a,b\n1,2\n"
    assert (tmp_path / "entidad.csv").read_text().startswith("id_entidad")
    assert not list(tmp_path.glob("*.parcial"))


def test_bajar_no_deja_en_la_cache_un_archivo_sin_filas(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(td, "CACHE", tmp_path)
    for contenido in (b"", b"a,b\n", b"<html>Not Found</html>"):
        with pytest.raises(SystemExit, match="hechos_contratos.csv"):
            td.bajar(pedir=lambda url: contenido)
        assert not list(tmp_path.iterdir())


def test_pedir_reintenta_5xx_y_cortes_pero_no_404(monkeypatch):
    import io
    import urllib.error

    import pytest
    respuestas = [urllib.error.HTTPError("u", 502, "no", {}, None), urllib.error.URLError("sin red"), io.BytesIO(b"ok")]

    def urlopen(url, timeout):
        r = respuestas.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(td.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(td.time, "sleep", lambda s: None)
    assert td.pedir("https://x/hechos_contratos.csv") == b"ok"

    def no_existe(url, timeout):
        raise urllib.error.HTTPError(url, 404, "no", {}, None)
    monkeypatch.setattr(td.urllib.request, "urlopen", no_existe)
    with pytest.raises(urllib.error.HTTPError):
        td.pedir("https://x/hechos_contratos.csv")
