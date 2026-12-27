"""
Historico del Kino (Loteria de Concepcion): 14 numeros del 1 al 25.

    parsear_anual(html, anio)   -> list[dict]       pagina anual de lotochile.com
    parsear_respaldo(html)      -> tuple | None     pagina de un sorteo del respaldo
    actualizar_kino(...)        -> (DataFrame, dict de estadisticas)

La fuente principal es HTML estatico, asi que no hace falta Selenium. A veces
pierde sorteos; esos se buscan uno a uno en resultadoskinochile.com. La columna
'fuente' indica de donde salio cada fila.

Uso:
    python kino.py
"""
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from consolidar_datos import detectar_huecos

BASE = Path(__file__).parent
MAESTRO = BASE / "data" / "kino_historico.csv"
UNIVERSO = 25
POR_SORTEO = 14
NUMS = [f"n{i}" for i in range(1, POR_SORTEO + 1)]
COLS = ["sorteo", "fecha", "fuente"] + NUMS

URL_ANUAL = "https://www.lotochile.com/kino/{}"
URL_DIA = "https://www.resultadoskinochile.com/{:%Y/%m/%d}/"
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]

# La fuente principal no publica el numero de sorteo: se deriva del calendario.
# Miercoles y domingo, mas el viernes desde marzo de 2020.
INICIO = pd.Timestamp("2016-09-04")
PRIMER_VIERNES = pd.Timestamp("2020-03-13")
ANCLA = (pd.Timestamp("2026-12-13"), 3318)


def calendario(hasta):
    """Serie fecha -> numero de sorteo, desde INICIO hasta 'hasta'."""
    dias = pd.date_range(INICIO, max(pd.Timestamp(hasta), ANCLA[0]))
    dias = dias[dias.dayofweek.isin([2, 6])
                | ((dias.dayofweek == 4) & (dias >= PRIMER_VIERNES))]
    primero = ANCLA[1] - dias.get_loc(ANCLA[0])
    serie = pd.Series(range(primero, primero + len(dias)), index=dias)
    return serie[:pd.Timestamp(hasta)]


def validos(numeros):
    return (len(numeros) == len(set(numeros)) == POR_SORTEO
            and all(1 <= n <= UNIVERSO for n in numeros))


def parsear_anual(html, anio):
    """Sorteos de una pagina anual; descarta los que no traen 14 validos."""
    filas = []
    for caja in BeautifulSoup(html, "html.parser").select(
            ".rrm-single-result-wrap"):
        titulo = caja.select_one(".rrm-year-results-date")
        m = re.search(r"(\d{1,2}) (\w+)", titulo.text) if titulo else None
        if not m or m[2] not in MESES:
            continue
        numeros = sorted(int(s.text) for s in caja.select(".rrm-main-draw span")
                         if s.text.strip().isdigit())
        if validos(numeros):
            fecha = pd.Timestamp(anio, MESES.index(m[2]) + 1, int(m[1]))
            filas.append({"fecha": fecha, **dict(zip(NUMS, numeros))})
    return filas


def parsear_respaldo(html):
    """(sorteo, numeros) de una pagina del respaldo, o None.

    Las paginas antiguas publican los numeros como imagen: devuelven None.
    """
    cuerpo = BeautifulSoup(html, "html.parser").select_one(".entry-content")
    texto = " ".join(cuerpo.get_text(" ").split()) if cuerpo else ""
    m = re.search(r"Kino: Sorteo (\d+) del .*? de \d{4} Kino((?: \d{2}){14})(?! ?\d)",
                  texto)
    if not m:
        return None
    numeros = sorted(int(n) for n in m[2].split())
    return (int(m[1]), numeros) if validos(numeros) else None


def _descargar(url):
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(pedido, timeout=25) as r:
        return r.read().decode("utf-8", errors="replace")


def buscar_en_respaldo(fecha, sorteo):
    """Numeros de un sorteo en el sitio de respaldo, o None si no esta."""
    try:
        listado = _descargar(URL_DIA.format(fecha))
        enlace = re.search(
            rf'href="(https://www\.resultadoskinochile\.com/[^"]*'
            rf'sorteo-{sorteo}-[^"]*)"', listado)
        hallado = parsear_respaldo(_descargar(enlace[1])) if enlace else None
    except urllib.error.URLError:            # incluye el 404 de un dia sin nada
        return None
    return hallado[1] if hallado and hallado[0] == sorteo else None


def actualizar_kino(log=print, pausa=0.5):
    """Descarga lo que falte y lo integra al maestro.

    Baja solo los anios desde el ultimo sorteo guardado (todos la primera vez)
    y busca en el respaldo los sorteos ausentes de esos anios.
    """
    ayer = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    previo = (pd.read_csv(MAESTRO, parse_dates=["fecha"]) if MAESTRO.exists()
              else pd.DataFrame(columns=COLS))
    desde = previo["fecha"].max().year if len(previo) else INICIO.year

    filas = []
    for anio in range(desde, pd.Timestamp.today().year + 1):
        try:
            nuevas = parsear_anual(_descargar(URL_ANUAL.format(anio)), anio)
        except urllib.error.HTTPError as e:
            if e.code != 404:                # el anio recien empieza
                raise
            nuevas = []
        log(f"{anio}: {len(nuevas)} sorteos en la fuente principal")
        filas += nuevas
        time.sleep(pausa)
    if not filas:
        raise RuntimeError("La fuente principal no devolvio ningun sorteo; "
                           "puede haber cambiado de estructura.")

    cal = calendario(pd.Timestamp.today())
    bajado = pd.DataFrame(filas).drop_duplicates("fecha")
    fuera = bajado[~bajado["fecha"].isin(cal.index)]
    if len(fuera):
        raise RuntimeError(
            "Hay sorteos fuera del calendario miercoles/viernes/domingo "
            f"(ej. {fuera['fecha'].iloc[0]:%Y-%m-%d}); revisar antes de "
            "numerarlos.")
    bajado["sorteo"] = bajado["fecha"].map(cal)
    bajado["fuente"] = "lotochile"

    # El maestro manda, pero una diferencia con la fuente no se calla.
    comun = previo.merge(bajado, on="sorteo", suffixes=("", "_b"))
    distintos = [int(f["sorteo"]) for _, f in comun.iterrows()
                 if any(f[n] != f[f"{n}_b"] for n in NUMS)]
    if distintos:
        log(f"AVISO: {len(distintos)} sorteos difieren de lo ya guardado "
            f"(ej. {distintos[:5]}); se conserva lo guardado.")

    nuevos = bajado[~bajado["sorteo"].isin(previo["sorteo"])]
    df = pd.concat([previo, nuevos]) if len(previo) else nuevos

    rescatadas = []
    esperados = cal[(cal.index.year >= desde) & (cal.index <= ayer)]
    for fecha, sorteo in esperados[~esperados.isin(df["sorteo"])].items():
        numeros = buscar_en_respaldo(fecha, sorteo)
        if numeros:
            rescatadas.append({"sorteo": sorteo, "fecha": fecha,
                               "fuente": "respaldo", **dict(zip(NUMS, numeros))})
        time.sleep(pausa)
    if rescatadas:
        log(f"{len(rescatadas)} sorteos rescatados del sitio de respaldo")
        df = pd.concat([df, pd.DataFrame(rescatadas)])

    df = (df[COLS].astype({c: int for c in ["sorteo"] + NUMS})
          .sort_values("sorteo", ascending=False).reset_index(drop=True))
    df.to_csv(MAESTRO, index=False, date_format="%Y-%m-%d")

    huecos = detectar_huecos(df)
    stats = {"total_sorteos": len(df), "sorteos_nuevos": len(df) - len(previo),
             "sorteos_faltantes": sum(b - a + 1 for a, b in huecos)}
    log(f"Total: {len(df)} sorteos ({df['sorteo'].min()} a "
        f"{df['sorteo'].max()}), {stats['sorteos_nuevos']} nuevos, "
        f"{stats['sorteos_faltantes']} ausentes en ambas fuentes")
    return df, stats


if __name__ == "__main__":
    actualizar_kino()
