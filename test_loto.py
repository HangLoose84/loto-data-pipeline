"""Pruebas sin red. Ejecutar con: python test_loto.py  (o pytest)"""
import numpy as np
import pandas as pd

import generador_apuestas as gen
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
