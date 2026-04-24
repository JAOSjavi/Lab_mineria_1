from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


@dataclass(frozen=True)
class ExerciseConfig:
    label: str
    model_path: Path
    data_path: Path
    default_features: tuple[str, ...]
    default_target: str
    help_text: str


BASE_DIR: Path = Path(__file__).resolve().parent

EXERCISES: dict[str, ExerciseConfig] = {
    "dolar": ExerciseConfig(
        label="Dolar",
        model_path=BASE_DIR / "dolar_model.joblib",
        data_path=BASE_DIR / "dolar_data.csv",
        default_features=("Dia", "Inflacion", "Tasa_interes"),
        default_target="Precio_Dolar",
        help_text="Prediccion del precio del dolar.",
    ),
    "glucosa": ExerciseConfig(
        label="Glucosa",
        model_path=BASE_DIR / "modelo_glucosa.pkl",
        data_path=BASE_DIR / "glucosa_data.csv",
        default_features=("Edad", "IMC", "Actividad_Fisica", "Edad2"),
        default_target="Nivel_Glucosa",
        help_text="Prediccion del nivel de glucosa.",
    ),
    "energia": ExerciseConfig(
        label="Energia",
        model_path=BASE_DIR / "energia_model.joblib",
        data_path=BASE_DIR / "energia_data.csv",
        default_features=("Temperatura", "Hora", "Dia_Semana"),
        default_target="Consumo_Energia",
        help_text="Prediccion del consumo de energia electrica.",
    ),
}


def infer_feature_names_from_model(model: Any) -> list[str] | None:
    feature_names_in: Any = getattr(model, "feature_names_in_", None)
    if feature_names_in is None:
        return None
    try:
        feature_names_list: list[str] = [str(item) for item in feature_names_in]
    except TypeError:
        return None
    return feature_names_list if feature_names_list else None


def load_bundle(model_path: Path) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No existe el archivo de modelo: {model_path.name}. "
            "Entrena/exporta ese ejercicio para habilitarlo en la interfaz."
        )
    bundle: Any = joblib.load(model_path)
    if isinstance(bundle, dict):
        if "model" not in bundle:
            raise KeyError(f"El archivo {model_path.name} no contiene la clave 'model'.")
        return bundle
    if hasattr(bundle, "predict"):
        inferred_feature_names: list[str] | None = infer_feature_names_from_model(bundle)
        return {"model": bundle, "feature_names": inferred_feature_names}
    raise ValueError(
        f"Formato invalido en {model_path.name}: se esperaba un dict o un modelo con metodo predict()."
    )


def predict_from_bundle(bundle: dict[str, Any], feature_names: list[str], values: list[float]) -> float:
    model: Any = bundle["model"]
    x_df: pd.DataFrame = pd.DataFrame([values], columns=feature_names, dtype=np.float64)
    try:
        pred: Any = model.predict(x_df)
    except Exception:
        x_array: np.ndarray = np.array([values], dtype=np.float64)
        pred = model.predict(x_array)
    return float(pred[0])


def load_real_data(data_path: Path) -> pd.DataFrame | None:
    if not data_path.is_file():
        return None
    return pd.read_csv(data_path)


def app() -> None:
    st.set_page_config(page_title="Prediccion de Modelos", layout="centered")
    st.title("Interfaz Web Basica de Prediccion")
    st.caption("Selecciona un ejercicio, ingresa variables independientes y obten la prediccion.")

    options: list[str] = list(EXERCISES.keys())
    selected_key: str = st.selectbox(
        "Ejercicio",
        options=options,
        format_func=lambda key: EXERCISES[key].label,
    )
    cfg: ExerciseConfig = EXERCISES[selected_key]

    st.markdown(f"**Ejercicio seleccionado:** {cfg.label}")
    st.write(cfg.help_text)

    try:
        bundle: dict[str, Any] = load_bundle(cfg.model_path)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        st.error(str(exc))
        st.info(
            "La app esta preparada para los 3 ejercicios, pero solo permite predecir "
            "los que ya tengan su archivo .joblib exportado."
        )
        return

    feature_names_raw: Any = bundle.get("feature_names")
    target_name_raw: Any = bundle.get("target_name", cfg.default_target)

    if isinstance(feature_names_raw, (list, tuple, np.ndarray, pd.Index)) and len(feature_names_raw) > 0:
        feature_names: list[str] = [str(item) for item in feature_names_raw]
    else:
        feature_names = [str(item) for item in cfg.default_features]
    target_name: str = str(target_name_raw)

    with st.form("predict_form"):
        input_map: dict[str, float] = {}
        for feature in feature_names:
            if feature == "Edad2" and "Edad" in feature_names:
                continue
            value: float = st.number_input(f"{feature}", value=0.0, format="%.4f")
            input_map[feature] = value

        if "Edad2" in feature_names and "Edad" in input_map:
            edad2: float = float(input_map["Edad"] ** 2)
            st.number_input(
                "Edad2 (calculada automaticamente como Edad^2)",
                value=edad2,
                format="%.4f",
                disabled=True,
            )
            input_map["Edad2"] = edad2

        input_values: list[float] = [float(input_map[feature]) for feature in feature_names]
        submitted: bool = st.form_submit_button("Predecir")

    if submitted:
        try:
            prediction: float = predict_from_bundle(bundle, feature_names, input_values)
        except Exception as exc:  # Error descriptivo para debugging rapido
            st.error(f"Error al predecir con {cfg.model_path.name}: {exc}")
            return

        st.success(f"Prediccion de {target_name}: {prediction:.4f}")

        row_data: dict[str, float] = {feature: value for feature, value in zip(feature_names, input_values)}
        row_data[target_name] = prediction
        result_df: pd.DataFrame = pd.DataFrame([row_data])

        st.subheader("Resultado en tabla")
        st.dataframe(result_df, use_container_width=True)

        real_df: pd.DataFrame | None = load_real_data(cfg.data_path)
        if real_df is not None and target_name in real_df.columns:
            st.subheader("Prediccion vs valores reales")

            y_real: pd.Series = pd.to_numeric(real_df[target_name], errors="coerce")
            valid_mask: pd.Series = y_real.notna()
            real_df_plot: pd.DataFrame = real_df.loc[valid_mask].copy()
            real_df_plot[target_name] = y_real.loc[valid_mask].to_numpy()

            x_feature_name: str | None = None
            if "Dia" in feature_names and "Dia" in real_df_plot.columns:
                x_feature_name = "Dia"
            elif "Hora" in feature_names and "Hora" in real_df_plot.columns:
                x_feature_name = "Hora"

            fig, ax = plt.subplots(figsize=(10, 4))

            if "Dia_Semana" in feature_names and "Hora" in feature_names and "Dia_Semana" in real_df_plot.columns and "Hora" in real_df_plot.columns:
                day_series: pd.Series = pd.to_numeric(real_df_plot["Dia_Semana"], errors="coerce")
                hour_series: pd.Series = pd.to_numeric(real_df_plot["Hora"], errors="coerce")
                dh_mask: pd.Series = day_series.notna() & hour_series.notna()
                real_df_plot = real_df_plot.loc[dh_mask].copy()
                real_df_plot["Dia_Semana"] = day_series.loc[dh_mask].to_numpy()
                real_df_plot["Hora"] = hour_series.loc[dh_mask].to_numpy()

                slot_df: pd.DataFrame = (
                    real_df_plot.groupby(["Dia_Semana", "Hora"], as_index=False)[target_name]
                    .mean()
                    .sort_values(["Dia_Semana", "Hora"])
                    .reset_index(drop=True)
                )
                slot_df["x_vis"] = (slot_df["Dia_Semana"] - 1.0) + (slot_df["Hora"] - 1.0) / 24.0

                ax.plot(
                    slot_df["x_vis"].to_numpy(),
                    slot_df[target_name].to_numpy(),
                    color="#1f77b4",
                    lw=1.2,
                    label="Real",
                )

                pred_x: float = (float(row_data["Dia_Semana"]) - 1.0) + (float(row_data["Hora"]) - 1.0) / 24.0
                ax.scatter([pred_x], [prediction], color="red", s=80, zorder=5, label="Predicho (punto rojo)")
                ax.set_xlim(0, 7)
                ax.set_xticks(np.arange(7, dtype=np.float64) + 0.5)
                ax.set_xticklabels(["Lun", "Mar", "Mie", "Jue", "Vie", "Sab", "Dom"])
                for day_sep in range(1, 7):
                    ax.axvline(day_sep, color="0.75", lw=0.8, ls="--", alpha=0.7)
                ax.set_xlabel("Dia de la semana (hora como fraccion dentro de cada dia)")
            elif x_feature_name is not None:
                x_real: pd.Series = pd.to_numeric(real_df_plot[x_feature_name], errors="coerce")
                xy_mask: pd.Series = x_real.notna()
                real_df_plot = real_df_plot.loc[xy_mask].copy()
                real_df_plot[x_feature_name] = x_real.loc[xy_mask].to_numpy()
                real_df_plot = real_df_plot.sort_values(x_feature_name)

                ax.plot(
                    real_df_plot[x_feature_name].to_numpy(),
                    real_df_plot[target_name].to_numpy(),
                    color="#1f77b4",
                    lw=1.2,
                    label="Real",
                )

                pred_x: float = float(row_data[x_feature_name])
                ax.scatter([pred_x], [prediction], color="red", s=80, zorder=5, label="Predicho (punto rojo)")
                ax.set_xlabel(x_feature_name)
            else:
                x_real_idx: np.ndarray = np.arange(len(real_df_plot), dtype=np.int32)
                ax.plot(x_real_idx, real_df_plot[target_name].to_numpy(), color="#1f77b4", lw=1.2, label="Real")
                pred_x_idx: int = len(real_df_plot) - 1
                ax.scatter(
                    [pred_x_idx],
                    [prediction],
                    color="red",
                    s=80,
                    zorder=5,
                    label="Predicho (punto rojo)",
                )
                ax.set_xlabel("Indice de muestra")

            ax.set_ylabel(target_name)
            ax.set_title(f"{cfg.label}: valor predicho sobre serie real")
            ax.legend(loc="best")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info(
                f"No se pudo graficar contra reales. Verifica '{cfg.data_path.name}' "
                f"y la columna objetivo '{target_name}'."
            )


if __name__ == "__main__":
    app()
