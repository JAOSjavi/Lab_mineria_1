"""
Ejercicio 1 — Predicción del precio del dólar (CRISP-DM + regresión lineal múltiple)

Fases CRISP-DM (resumen en código):
- Comprensión del negocio: predecir Precio_Dolar a partir de contexto macro (día, inflación, tasa).
- Comprensión de los datos: inspección y calidad básica.
- Preparación: selección de variables, partición entrenamiento/prueba.
- Modelado: regresión lineal múltiple (sklearn).
- Evaluación: MSE y R² en conjunto de prueba.
- Despliegue: exportar el modelo con joblib para uso en dolar_endpoint.py.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Rutas
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dolar_data.csv"
MODEL_PATH = BASE_DIR / "dolar_model.joblib"
PLOTS_PATH = BASE_DIR / "dolar_relaciones_independientes.png"

FEATURE_NAMES = ("Dia", "Inflacion", "Tasa_interes")
TARGET_NAME = "Precio_Dolar"

# En dolar_data.csv la inflacion suele venir como FRACCION del porcentaje (0.02 = 2%),
# mientras Tasa_interes ya esta en PUNTOS PORCENTUALES (5.4 = 5.4%). Para comparar e
# interpretar en la misma escala, al cargar se pasa inflacion a puntos % (x100).
# Si su CSV ya tiene inflacion en la misma escala que la tasa, ponga esto en False.
INFLACION_CSV_FRACCION_A_PORCIENTO: bool = True


def add_marginal_gaussian_bell_x_1d(
    ax: plt.Axes,
    xv: np.ndarray,
    x_name: str,
    line_color: str,
    height_frac: str = "22%",
    pad: float = 0.1,
) -> None:
    """
    Campana 1D sobre la variable independiente del eje X (Inflacion o Tasa_interes):
    PDF de N(mu, sigma) con MLE (media y desv. muestral de xv), eje superior compartiendo X.
    """
    xv = np.asarray(xv, dtype=np.float64).ravel()
    divider = make_axes_locatable(ax)
    ax_top = divider.append_axes("top", size=height_frac, pad=pad, sharex=ax)
    ax_top.xaxis.set_tick_params(labelbottom=False)
    ax_top.set_yticks([])
    ax_top.set_ylabel("dens.", fontsize=8)
    xs = np.linspace(float(xv.min()), float(xv.max()), 400)
    mu_x = float(np.mean(xv))
    sig_x = float(np.std(xv, ddof=1))
    if sig_x < 1e-12:
        sig_x = 1e-12
    pdf_x = norm.pdf(xs, loc=mu_x, scale=sig_x)
    ax_top.fill_between(xs, 0.0, pdf_x, alpha=0.35, color=line_color, zorder=1)
    ax_top.plot(xs, pdf_x, color=line_color, lw=1.4, zorder=2)
    ax_top.set_ylim(bottom=0.0)
    ax_top.set_title(f"N(mu,sig): {x_name}", fontsize=7, pad=2)


def main() -> None:
    # --- Comprensión y preparación de datos ---
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"No se encontró el dataset: {DATA_PATH}. Coloque dolar_data.csv junto a dolar.py."
        )
    df = pd.read_csv(DATA_PATH)
    missing = df[list(FEATURE_NAMES) + [TARGET_NAME]].isna().sum()
    if missing.any():
        raise ValueError("Hay valores faltantes; revise el dataset.\n" + str(missing))

    if INFLACION_CSV_FRACCION_A_PORCIENTO:
        df = df.copy()
        df["Inflacion"] = pd.to_numeric(df["Inflacion"], errors="raise").astype(np.float64) * 100.0
        print(
            "Unidades (preparacion): Inflacion en CSV como fraccion (ej. 0.02 ~ 2%) -> "
            "ahora en puntos porcentuales (2.0), misma convencion que Tasa_interes (ej. 5.4).",
            flush=True,
        )
        print()

    X: pd.DataFrame = df.loc[:, list(FEATURE_NAMES)]
    y: pd.Series = df[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    # --- Modelado ---
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # --- Evaluación (MSE y R²; principalmente en prueba) ---
    mse_train = mean_squared_error(y_train, y_train_pred)
    mse_test = mean_squared_error(y_test, y_test_pred)
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)

    print("=" * 60)
    print("Métricas de desempeño")
    print("=" * 60)
    print(f"Conjunto entrenamiento — MSE: {mse_train:.4f}  |  R²: {r2_train:.4f}")
    print(f"Conjunto prueba        — MSE: {mse_test:.4f}  |  R²: {r2_test:.4f}")
    print()

    # --- Interpretación de coeficientes (regresión múltiple) ---
    intercept: float = float(model.intercept_)
    coefs: np.ndarray = model.coef_
    print("=" * 60)
    print("Interpretación de coeficientes (efecto marginal con otras variables fijas)")
    print("Ecuación: Precio_Dolar = b0 + b1*Dia + b2*Inflacion + b3*Tasa_interes + error")
    print("=" * 60)
    print(f"Término independiente (b0 / intercepto): {intercept:.6f}")
    for name, beta in zip(FEATURE_NAMES, coefs, strict=True):
        direction = "aumenta" if beta > 0 else "disminuye"
        print(
            f"  {name:12s} (b): {beta:+.6f}  ->  al subir 1 unidad de {name}, el precio "
            f"predicho {direction} en |{abs(beta):.6f} (manteniendo el resto constante)."
        )
    print()
    print(
        "Nota: 'Dia' actua como tendencia lineal en el calendario de observaciones; "
        "los coeficientes b de inflacion e interes reflejan asociacion lineal parcial, no causalidad."
    )
    print()

    # --- Gráficas: relación de cada independiente con Precio_Dolar ---
    # Sin constrained_layout: make_axes_locatable y subplots se combinan mejor con tight_layout.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    bell_colors = (None, "#c87137", "#238b45")
    for ax, col, color, bell_c in zip(axes, FEATURE_NAMES, colors, bell_colors, strict=True):
        xv = df[col].to_numpy(dtype=np.float64)
        yv = y.to_numpy(dtype=np.float64)
        ax.scatter(xv, yv, alpha=0.55, s=14, c=color, edgecolors="none", zorder=2)
        x_label = col
        if col == "Inflacion":
            x_label = "Inflacion (puntos %)"
        elif col == "Tasa_interes":
            x_label = "Tasa_interes (puntos %)"
        ax.set_xlabel(x_label)
        ax.set_ylabel(TARGET_NAME)
        ax.set_title(f"{col} vs {TARGET_NAME}")
        if bell_c is not None:
            add_marginal_gaussian_bell_x_1d(ax, xv, x_name=col, line_color=bell_c)
    fig.suptitle(
        "Relacion bivariada; campana 1D = PDF normal (MLE) de Inflacion y de Tasa_interes (eje X)",
        fontsize=11,
        y=1.02,
    )
    # Evitar tight_layout aqui: con ejes anexados por make_axes_locatable puede colgarse o recalcular mal.
    fig.subplots_adjust(top=0.76, wspace=0.45)
    fig.savefig(PLOTS_PATH, dpi=150)
    print(f"Gráficas guardadas en: {PLOTS_PATH}")
    plt.close(fig)

    # --- Exportar modelo (despliegue) ---
    payload = {
        "model": model,
        "feature_names": list(FEATURE_NAMES),
        "target_name": TARGET_NAME,
        "metrics": {
            "mse_train": mse_train,
            "mse_test": mse_test,
            "r2_train": r2_train,
            "r2_test": r2_test,
        },
        "units": {
            "Inflacion": (
                "puntos porcentuales (2.0 = 2%); si INFLACION_CSV_FRACCION_A_PORCIENTO, "
                "el CSV original estaba en fraccion y se aplico x100 al cargar."
            ),
            "Tasa_interes": "puntos porcentuales (5.4 = 5.4%).",
            "Dia": "indice o dia ordinal (sin unidad de porcentaje).",
        },
        "inflation_scaled_from_csv_fraction": INFLACION_CSV_FRACCION_A_PORCIENTO,
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"Modelo y metadatos exportados a: {MODEL_PATH}")
    print("Para servir predicciones: python dolar_endpoint.py")


if __name__ == "__main__":
    main()
