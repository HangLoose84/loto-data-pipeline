"""Pruebas sin red. Ejecutar con: python test_loto.py  (o pytest)"""
import numpy as np
import pandas as pd

import generador_apuestas as gen
import kino
from consolidar_datos import MAESTRO, detectar_huecos, mapa_sorteo_fecha
from modelo_clasificacion import (NUMS, chi_cuadrado, construir_features,
                                  matriz_apariciones)
from scraper_polla import parsear_fila


def test_parsear_fila():
    def fila(numeros, sorteo="Número de sorteo5245"):
        return parsear_fila(["", sorteo, "Fecha20/03/2025 21:00", numeros])

    ok = fila("1 - 9 - 17 - 25 - 33 - 41 - 7")
    assert ok["Sorteo"] == 5245
    assert ok["Fecha"] == pd.Timestamp("2025-03-20 21:00")
    assert [ok[f"Numero {i}"] for i in range(1, 7)] == [1, 9, 17, 25, 33, 41]
    assert ok["Comodin"] == 7
    assert fila("Resultados no disponible") is None
    assert fila("1 - 9 - 17 - 25 - 33 - 42 - 7") is None        # fuera de rango
    assert fila("1 - 9 - 17 - 25 - 33 - 41 - 7", "Sorteo") is None  # encabezado


def test_maestro_integro():
    df = pd.read_csv(MAESTRO, parse_dates=["fecha"])
    assert df["sorteo"].is_unique and detectar_huecos(df) == []
    assert df[NUMS + ["comodin"]].stack().between(1, 41).all()
    assert (df[NUMS].nunique(axis=1) == 6).all()
    mapa_sorteo_fecha(df[["sorteo", "fecha"]])   # falla si alguna no calza


def test_features_sin_leakage():
    df = (pd.read_csv(MAESTRO, parse_dates=["fecha"])
            .sort_values("sorteo").head(400))
    M = matriz_apariciones(df)
    X, _ = construir_features(M, df["fecha"])
    for t in (0, 5, 200, 398):
        alterada = M.copy()
        alterada[t] = 1 - M[t]
        Y, _ = construir_features(alterada, df["fecha"])
        assert np.array_equal(X[:t + 1], Y[:t + 1])
        assert not np.array_equal(X[t + 1:], Y[t + 1:])


def test_chi_cuadrado_calibrado():
    # Con sorteos justos simulados la media debe ser 40, los grados de
    # libertad; sin la correccion daria 35.
    rng = np.random.default_rng(0)
    medias = []
    for _ in range(300):
        orden = rng.random((500, 41)).argsort(axis=1)
        medias.append(chi_cuadrado((orden < 6).astype(int))[0])
    assert abs(np.mean(medias) - 40) < 2


def test_kino_parseo():
    def caja(numeros):
        spans = "".join(f"<span nm> {n:02d}</span>" for n in numeros)
        return ('<div class="rrm-single-result-wrap">'
                '<p class="rrm-year-results-date">Resultado 25 Diciembre</p>'
                f'<div class="rrm-draw-numbers rrm-main-draw">{spans}</div>'
                '<div class="rrm-draw-numbers"><span nm> 25</span></div></div>')

    filas = kino.parsear_anual(caja(range(1, 15)) + caja(range(1, 14))
                               + caja(range(13, 27)), 2026)
    assert len(filas) == 1                   # descarta 13 numeros y el 26
    assert filas[0]["fecha"] == pd.Timestamp("2026-12-25")
    assert [filas[0][n] for n in kino.NUMS] == list(range(1, 15))

    texto = " ".join(f"{n:02d}" for n in range(1, 15))
    pagina = ('<div class="entry-content">Kino: Sorteo 3297 del 25 de octubre '
              f'de 2026 Kino {texto} Categoría</div>')
    assert kino.parsear_respaldo(pagina) == (3297, list(range(1, 15)))
    # Con 15 numeros no se sabe cual sobra: se descarta.
    assert kino.parsear_respaldo(pagina.replace(texto, texto + " 15")) is None
    assert kino.parsear_respaldo('<div class="entry-content">x</div>') is None


def test_kino_calendario_y_maestro():
    cal = kino.calendario("2026-12-26")
    # Numeros publicados por otras paginas, en ambos regimenes de dias.
    for fecha, sorteo in [("2017-10-11", 2008), ("2017-10-15", 2009),
                          ("2022-04-13", 2587), ("2023-10-27", 2828),
                          ("2024-06-05", 2923), ("2026-08-19", 3268)]:
        assert cal[fecha] == sorteo

    df = pd.read_csv(kino.MAESTRO, parse_dates=["fecha"])
    assert df["sorteo"].is_unique
    assert all(kino.validos(f) for f in df[kino.NUMS].to_numpy().tolist())
    assert (df["fecha"].map(kino.calendario(df["fecha"].max()))
            == df["sorteo"]).all()


def test_reglas_del_generador():
    C, _, estructurales, no_historica = gen._base()
    grilla = gen.reglas_grilla(C, 6, 3)

    def rechazan(*combo):
        i = np.flatnonzero((C == combo).all(axis=1))[0]
        return " | ".join(n for n, ok in estructurales + grilla if not ok[i])

    assert "consecutivos" in rechazan(1, 2, 3, 4, 5, 6)
    assert "paso redondo" in rechazan(5, 10, 15, 20, 25, 30)
    assert "pares" in rechazan(2, 8, 14, 22, 34, 40)
    assert "por columna" in rechazan(1, 7, 13, 19, 25, 31)
    assert rechazan(4, 8, 19, 36, 37, 40) == ""
    assert (~no_historica).sum() == len(gen.combinaciones_historicas())


if __name__ == "__main__":
    for nombre, prueba in list(globals().items()):
        if nombre.startswith("test_"):
            prueba()
            print("OK ", nombre)
