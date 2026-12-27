"""
Modelo honesto: en vez de predecir "el numero de la posicion 3" como una
variable continua (lo que solo aprende la estadistica de orden), estima
P(k) = probabilidad de que el numero k salga en el proximo sorteo, para
k = 1..41.

Tres decisiones que separan esto de un backtest enganoso:

1. Split temporal estricto. Se entrena con sorteos <= N y se predice el N+1.
   Ningun sorteo futuro entra al entrenamiento, ni siquiera a traves de las
   features (todas se calculan con ventanas que terminan en N).
2. Formulacion multi-etiqueta. Una fila por (sorteo, numero), etiqueta binaria
   "salio / no salio". Un unico clasificador aprende P(k) y los 41 numeros
   se rankean por probabilidad.
3. Metrica real: aciertos sobre 6. El RMSE sobre posiciones ordenadas es
   irrelevante; lo que importa es cuantos numeros del sorteo se aciertan.

El resultado esperado -- y el punto del ejercicio -- es que el modelo NO
supere al azar de forma significativa.

Uso:
    python modelo_clasificacion.py [--test N] [--refit N] [--juego loto|kino]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss

BASE = Path(__file__).parent
MAESTRO = BASE / "data" / "loto_historico.csv"
NUMS = [f"n{i}" for i in range(1, 7)]
UNIVERSO = 41       # numeros del 1 al 41
POR_SORTEO = 6      # numeros que salen en cada sorteo
VENTANAS = (10, 25, 50, 100, 250)

# juego -> (archivo maestro, tamano del universo, numeros por sorteo)
JUEGOS = {
    "loto": (MAESTRO, UNIVERSO, POR_SORTEO),
    "kino": (BASE / "data" / "kino_historico.csv", 25, 14),
}


def matriz_apariciones(df, universo=UNIVERSO, por_sorteo=POR_SORTEO):
    """Matriz binaria (n_sorteos x universo): 1 si el numero k salio.

    df debe venir ordenado cronologicamente (sorteo ascendente).
    """
    nums = [f"n{i}" for i in range(1, por_sorteo + 1)]
    M = np.zeros((len(df), universo), dtype=np.int8)
    filas = np.repeat(np.arange(len(df)), por_sorteo)
    cols = df[nums].to_numpy().ravel() - 1
    M[filas, cols] = 1
    return M


def construir_features(M, fechas):
    """Features causales por (sorteo t, numero k), calculadas solo con t' < t.

    Devuelve X con forma (n_sorteos, universo, n_features). La fila t nunca mira
    el sorteo t ni ninguno posterior.
    """
    n, universo = M.shape
    acum = np.cumsum(M, axis=0)                      # apariciones hasta t inclusive
    previo = np.vstack([np.zeros((1, universo)), acum[:-1]])  # hasta t-1

    feats, nombres = [], []

    t = np.arange(n).reshape(-1, 1)

    # Frecuencia relativa en las ultimas W extracciones (numeros "calientes").
    # ventana(t) = previo[t] - previo[t-w] = apariciones en los sorteos
    # [t-w, t-1], es decir sin tocar nunca el sorteo t.
    for w in VENTANAS:
        atrasado = np.vstack([np.zeros((min(w, n), universo)),
                              previo[:max(n - w, 0)]])
        feats.append((previo - atrasado) / np.maximum(np.minimum(t, w), 1))
        nombres.append(f"freq_{w}")

    # Frecuencia historica acumulada (desde el inicio de la serie)
    feats.append(previo / np.maximum(t, 1))
    nombres.append("freq_total")

    # Sorteos transcurridos desde la ultima aparicion (numeros "frios")
    gap = np.zeros((n, universo))
    ultima = np.full(universo, -1)
    for i in range(n):
        gap[i] = np.where(ultima >= 0, i - ultima, i + 1)
        ultima = np.where(M[i] == 1, i, ultima)
    feats.append(gap)
    nombres.append("gap")

    # Identidad del numero y estacionalidad del sorteo
    feats.append(np.tile(np.arange(1, universo + 1), (n, 1)))
    nombres.append("numero")
    feats.append(np.tile(fechas.dt.dayofweek.to_numpy().reshape(-1, 1),
                         (1, universo)))
    nombres.append("dia_semana")
    feats.append(np.tile(fechas.dt.month.to_numpy().reshape(-1, 1),
                         (1, universo)))
    nombres.append("mes")

    return np.stack(feats, axis=-1), nombres


def aciertos_top(probas, reales):
    """De los numeros mas probables (tantos como se sortean), cuantos salieron."""
    top = np.argsort(-probas)[:len(reales)] + 1
    return len(set(top) & set(reales))


def evaluar(nombre, aciertos, universo=UNIVERSO, por_sorteo=POR_SORTEO):
    """Compara la media de aciertos contra el azar puro.

    Bajo la hipotesis nula (sorteo justo, eleccion sin informacion) los
    aciertos siguen una hipergeometrica (en el Loto: 6 de 41, 6 marcados).
    """
    a = np.asarray(aciertos, dtype=float)
    dist = stats.hypergeom(universo, por_sorteo, por_sorteo)
    mu, sigma = dist.mean(), dist.std()
    err = sigma / np.sqrt(len(a))
    z = (a.mean() - mu) / err
    p = stats.norm.sf(abs(z)) * 2

    if p >= 0.05:
        veredicto = "indistinguible del azar"
    elif z > 0:
        veredicto = "SUPERA al azar (p<0.05)"
    else:
        # Ocurre por casualidad: con varias comparaciones, un p<0.05 aislado
        # es esperable y no indica que la estrategia sea peor sistematicamente.
        veredicto = "por DEBAJO del azar (p<0.05)"
    print(f"  {nombre:<28} {a.mean():.4f}   z = {z:+5.2f}   p = {p:.3f}"
          f"   {veredicto}")
    return a.mean(), z, p


def chi_cuadrado(M):
    """Uniformidad de los numeros. Devuelve (estadistico, p).

    Dentro de un sorteo los numeros salen sin repeticion, lo que reduce la
    varianza de los conteos respecto de la multinomial que supone el
    chi-cuadrado clasico. El factor (41-1)/(41-6), en el Loto, lo corrige.
    """
    universo, por_sorteo = M.shape[1], M[0].sum()
    conteo = M.sum(axis=0)
    esperado = conteo.mean()
    chi2 = (((conteo - esperado) ** 2).sum() / esperado
            * (universo - 1) / (universo - por_sorteo))
    return chi2, stats.chi2.sf(chi2, universo - 1)


def main(n_test, cada, juego="loto"):
    maestro, universo, por_sorteo = JUEGOS[juego]
    nums = [f"n{i}" for i in range(1, por_sorteo + 1)]
    df = (pd.read_csv(maestro, parse_dates=["fecha"])
            .sort_values("sorteo").reset_index(drop=True))
    M = matriz_apariciones(df, universo, por_sorteo)
    X, nombres = construir_features(M, df["fecha"])
    n = len(df)
    inicio = n - n_test

    print(f"Dataset: {n} sorteos ({df['sorteo'].iloc[0]}-{df['sorteo'].iloc[-1]})")
    print(f"Entrenamiento inicial: sorteos hasta el indice {inicio} | "
          f"Test: {n_test} sorteos | reajuste cada {cada}\n")
    print(f"Features ({len(nombres)}): {', '.join(nombres)}\n")

    chi2, p = chi_cuadrado(M)
    print(f"Uniformidad (chi-cuadrado corregido): {chi2:.2f}   p = {p:.3f}\n")

    modelo = None
    hits_modelo, hits_azar, hits_frecuentes, hits_frios = [], [], [], []
    y_true_all, y_prob_all = [], []
    rng = np.random.default_rng(42)

    for t in range(inicio, n):
        # Reajuste periodico con ventana expansiva: solo sorteos < t
        if modelo is None or (t - inicio) % cada == 0:
            X_tr = X[:t].reshape(-1, X.shape[-1])
            y_tr = M[:t].ravel()
            modelo = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=4,
                l2_regularization=1.0, random_state=42)
            modelo.fit(X_tr, y_tr)

        probas = modelo.predict_proba(X[t])[:, 1]
        reales = df.loc[t, nums].to_numpy()

        hits_modelo.append(aciertos_top(probas, reales))
        y_true_all.append(M[t])
        y_prob_all.append(probas)

        # Baselines calculados con la misma informacion causal
        hits_azar.append(len(set(rng.choice(universo, por_sorteo,
                                            replace=False) + 1) & set(reales)))
        conteo = M[:t].sum(axis=0)
        hits_frecuentes.append(aciertos_top(conteo.astype(float), reales))
        hits_frios.append(aciertos_top(X[t][:, nombres.index("gap")], reales))

    y_true_all = np.concatenate(y_true_all)
    y_prob_all = np.concatenate(y_prob_all)

    print(f"Aciertos promedio sobre {por_sorteo} numeros:\n")
    evaluar("Modelo (HistGradientBoost)", hits_modelo, universo, por_sorteo)
    evaluar("Baseline azar puro", hits_azar, universo, por_sorteo)
    evaluar("Baseline mas frecuentes", hits_frecuentes, universo, por_sorteo)
    evaluar("Baseline mas atrasados", hits_frios, universo, por_sorteo)
    print(f"\n  {'Esperanza teorica del azar':<28} "
          f"{por_sorteo * por_sorteo / universo:.4f}")

    print("\nCalidad de las probabilidades estimadas:")
    print(f"  ROC AUC : {roc_auc_score(y_true_all, y_prob_all):.4f}  (0.5 = sin informacion)")
    print(f"  Log loss: {log_loss(y_true_all, y_prob_all):.4f}")
    base = np.full_like(y_prob_all, por_sorteo / universo)
    print(f"  Log loss prediciendo siempre {por_sorteo}/{universo}: {log_loss(y_true_all, base):.4f}")
    print(f"  Rango de P(k) estimadas: [{y_prob_all.min():.4f}, {y_prob_all.max():.4f}]"
          f"  (constante {por_sorteo}/{universo} = {por_sorteo / universo:.4f})")

    dist = pd.Series(hits_modelo).value_counts().sort_index()
    print(f"\nDistribucion de aciertos del modelo: {dist.to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=400,
                    help="sorteos finales reservados para el backtest")
    ap.add_argument("--refit", type=int, default=25,
                    help="cada cuantos sorteos se reentrena el modelo")
    ap.add_argument("--juego", choices=JUEGOS, default="loto")
    a = ap.parse_args()
    main(a.test, a.refit, a.juego)
