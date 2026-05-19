import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, accuracy_score
)
import joblib
from datetime import datetime, date
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors as rl_colors
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable, Image as RLImage)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

warnings.filterwarnings("ignore")

DATA_PATH     = "survey_procrastination.csv"
MODEL_PATH    = "mlp_model.pkl"
SCALER_PATH   = "scaler.pkl"
ENCODERS_PATH = "encoders.pkl"
RADAR_PATH    = "radar_temp.png"
PROGRESS_PATH = "progreso_usuario.json"
RANDOM_STATE  = 42
TEST_SIZE     = 0.20

LABEL_COLORS = {"Bajo": "#2ecc71", "Medio": "#f39c12", "Alto": "#e74c3c"}

FREQ_MAP   = {"Never": 0, "Occasionally": 1, "Sometimes": 2, "Often": 3, "Always": 4}
EFFECT_MAP = {"Not at all": 0, "Slightly": 1, "Moderately": 2, "Significantly": 3}
STRESS_MAP = {"Not at all": 0, "Slightly": 1, "Moderately": 2, "Significantly": 3}
BINARY_MAP = {"No": 0, "Yes": 1}
YEAR_MAP   = {"First Year": 0, "Second Year": 1, "Third Year": 2, "Fourth Year": 3}
SOCIO_MAP  = {"Low": 0, "Lower-middle": 1, "Middle": 2, "Upper-middle": 3, "High": 4}
HOURS_MAP  = {"0-5 hours": 0, "6-10 hours": 1, "11-15 hours": 2, "16+ hours": 3}
MOBILE_MAP = {"1-2 hours": 0, "3-4 hours": 1, "More than 4 hours": 2}
CGPA_MAP   = {"Below 2.50": 0, "2.50 - 2.99": 1, "3.00 - 3.49": 2, "3.50 - 3.74": 3, "3.75 - 4.00": 4}
SUB_MAP    = {"Never": 0, "Occasionally": 1, "Sometimes": 2, "Often": 3, "Always": 4}
DIST_MAP   = {"Never": 0, "Occasionally": 1, "Sometimes": 2, "Often": 3, "Always": 4}

FREQ_MAP_ES   = {"Nunca": 0, "Casi nunca": 1, "A veces": 2, "Frecuentemente": 3, "Siempre": 4}
EFFECT_MAP_ES = {"Para nada": 0, "Levemente": 1, "Moderadamente": 2, "Significativamente": 3}
STRESS_MAP_ES = {"Para nada": 0, "Levemente": 1, "Moderadamente": 2, "Significativamente": 3}
BINARY_MAP_ES = {"No": 0, "Sí": 1}
YEAR_MAP_ES   = {"Primer año": 0, "Segundo año": 1, "Tercer año": 2, "Cuarto año": 3}
SOCIO_MAP_ES  = {"Estrato 1": 0, "Estrato 2": 1, "Estrato 3": 2, "Estrato 4": 3, "Estrato 5 o 6": 4}
HOURS_MAP_ES  = {"0-5 horas": 0, "6-10 horas": 1, "11-15 horas": 2, "Más de 16 horas": 3}
MOBILE_MAP_ES = {"1-2 horas": 0, "3-4 horas": 1, "Más de 4 horas": 2}
CGPA_MAP_ES   = {"Menos de 3.0 (sobre 5.0)": 0, "3.0 - 3.4": 1, "3.5 - 3.9": 2, "4.0 - 4.4": 3, "4.5 - 5.0": 4}
SUB_MAP_ES  = {"Nunca": 0, "Casi nunca": 1, "A veces": 2, "Frecuentemente": 3, "Siempre": 4}
DIST_MAP_ES = {"Nunca": 0, "Casi nunca": 1, "A veces": 2, "Frecuentemente": 3, "Siempre": 4}

FEATURE_COLS = [
    "study_year", "socio-economic_background", "study_hours_per_week", "cgpa",
    "use_of_time_management", "procrastination_management_training",
    "procrastination_recovery_strategies", "hours_spent_on_mobile_non_academic",
    "study_session_distractions", "assignment_submission_timing",
    "assignment_delay_frequency", "last_minute_exam_preparation",
    "stress_due_to_procrastination",
]

RADAR_DIMS = {
    "Gestión\ndel tiempo": {
        "keys": ["use_of_time_management", "procrastination_management_training",
                 "procrastination_recovery_strategies"],
        "max": 4 + 1 + 1,
        "invert": False,
    },
    "Hábitos\nacadémicos": {
        "keys": ["study_hours_per_week", "cgpa", "assignment_submission_timing"],
        "max": 3 + 4 + 4,
        "invert": False,
    },
    "Distracciones\ndigitales": {
        "keys": ["hours_spent_on_mobile_non_academic", "study_session_distractions"],
        "max": 2 + 4,
        "invert": True,
    },
    "Aplazamiento\nde tareas": {
        "keys": ["assignment_delay_frequency", "last_minute_exam_preparation"],
        "max": 4 + 1,
        "invert": True,
    },
    "Estrés por\nprocrastinación": {
        "keys": ["stress_due_to_procrastination"],
        "max": 3,
        "invert": True,
    },
}

DAILY_HABITS = [
    {"key": "estudio_hoy", "text": "¿Estudiaste hoy según tu plan?", "icon": "📚"},
    {"key": "sin_distracciones", "text": "¿Evitaste distracciones digitales al estudiar?", "icon": "📵"},
    {"key": "tarea_entregada", "text": "¿Entregaste o avanzaste en alguna tarea pendiente?", "icon": "✅"},
    {"key": "planificaste", "text": "¿Planificaste tus actividades del día?", "icon": "🗓️"},
    {"key": "sin_estres", "text": "¿Te sentiste con bajo estrés académico hoy?", "icon": "😌"},
]


def load_and_preprocess(path):
    df = pd.read_csv(path)
    df["_score"] = (
        df["assignment_delay_frequency"].map(FREQ_MAP).fillna(0) * 2
        + df["effect_of_procrastination_on_grades"].map(EFFECT_MAP).fillna(0) * 2
        + df["stress_due_to_procrastination"].map(STRESS_MAP).fillna(0)
        + df["last_minute_exam_preparation"].map(BINARY_MAP).fillna(0) * 2
        + df["procrastination_and_grade_outcome"].map(BINARY_MAP).fillna(0)
    )
    q33 = df["_score"].quantile(0.33)
    q66 = df["_score"].quantile(0.66)

    def classify(s):
        if s <= q33:   return "Bajo"
        elif s <= q66: return "Medio"
        else:          return "Alto"

    df["procrastination_level"] = df["_score"].apply(classify)
    encoders = {}

    def encode_col(series, mapping):
        return series.map(mapping)

    df["study_year"]                          = encode_col(df["study_year"], YEAR_MAP)
    df["socio-economic_background"]           = encode_col(df["socio-economic_background"], SOCIO_MAP)
    df["study_hours_per_week"]                = encode_col(df["study_hours_per_week"], HOURS_MAP)
    df["cgpa"]                                = encode_col(df["cgpa"], CGPA_MAP)
    df["use_of_time_management"]              = encode_col(df["use_of_time_management"], FREQ_MAP)
    df["procrastination_management_training"] = encode_col(df["procrastination_management_training"], BINARY_MAP)
    df["procrastination_recovery_strategies"] = encode_col(df["procrastination_recovery_strategies"], BINARY_MAP)
    df["hours_spent_on_mobile_non_academic"]  = encode_col(df["hours_spent_on_mobile_non_academic"], MOBILE_MAP)
    df["study_session_distractions"]          = encode_col(df["study_session_distractions"], DIST_MAP)
    df["assignment_submission_timing"]        = encode_col(df["assignment_submission_timing"], SUB_MAP)
    df["assignment_delay_frequency"]          = encode_col(df["assignment_delay_frequency"], FREQ_MAP)
    df["last_minute_exam_preparation"]        = encode_col(df["last_minute_exam_preparation"], BINARY_MAP)
    df["stress_due_to_procrastination"]       = encode_col(df["stress_due_to_procrastination"], STRESS_MAP)

    le = LabelEncoder()
    le.fit(["Bajo", "Medio", "Alto"])
    df["target"] = le.transform(df["procrastination_level"])
    encoders["label"] = le

    df_clean = df[FEATURE_COLS + ["target", "procrastination_level"]].dropna()
    X = df_clean[FEATURE_COLS].values.astype(float)
    y = df_clean["target"].values
    labels_text = df_clean["procrastination_level"].values
    return X, y, labels_text, encoders, df_clean


def train_model(X, y, encoders):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
        alpha=0.001, learning_rate_init=0.001, max_iter=500,
        early_stopping=True, validation_fraction=0.1,
        random_state=RANDOM_STATE, verbose=False,
    )
    mlp.fit(X_train_s, y_train)
    y_pred = mlp.predict(X_test_s)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(mlp, scaler.transform(X), y, cv=cv, scoring="accuracy")

    metrics = {
        "accuracy":   accuracy_score(y_test, y_pred),
        "cv_mean":    cv_scores.mean(),
        "cv_std":     cv_scores.std(),
        "report":     classification_report(y_test, y_pred,
                          target_names=encoders["label"].classes_, output_dict=True),
        "cm":         confusion_matrix(y_test, y_pred),
        "y_test":     y_test,
        "y_pred":     y_pred,
        "loss_curve": mlp.loss_curve_,
    }

    joblib.dump(mlp,      MODEL_PATH)
    joblib.dump(scaler,   SCALER_PATH)
    joblib.dump(encoders, ENCODERS_PATH)

    print(f"\n{'='*50}")
    print(f"  RESULTADOS DEL MODELO MLP")
    print(f"{'='*50}")
    print(f"  Accuracy (test):      {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.1f}%)")
    print(f"  CV Accuracy (5-fold): {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    print(f"\n  Reporte de clasificación:")
    print(classification_report(y_test, y_pred, target_names=encoders["label"].classes_))

    return mlp, scaler, metrics


def plot_results(metrics, encoders, df_clean):
    le = encoders["label"]
    class_names    = le.classes_
    friendly_order = ["Bajo", "Medio", "Alto"]

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Dashboard - Modelo MLP: Predicción de Procrastinación",
                 fontsize=16, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
    colors = [LABEL_COLORS[c] for c in class_names]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(metrics["loss_curve"], color="#3498db", linewidth=2)
    ax1.set_title("Curva de Pérdida (Entrenamiento)", fontweight="bold")
    ax1.set_xlabel("Época"); ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.fill_between(range(len(metrics["loss_curve"])), metrics["loss_curve"], alpha=0.1, color="#3498db")

    ax2 = fig.add_subplot(gs[0, 1])
    ConfusionMatrixDisplay(confusion_matrix=metrics["cm"],
                           display_labels=class_names).plot(ax=ax2, colorbar=False, cmap="Blues")
    ax2.set_title("Matriz de Confusión", fontweight="bold")

    ax3 = fig.add_subplot(gs[1, 0])
    report  = metrics["report"]
    f1_scores = [report[c]["f1-score"] for c in class_names]
    bars = ax3.bar(class_names, f1_scores, color=colors, edgecolor="white", linewidth=1.5)
    ax3.set_title("F1-Score por Clase", fontweight="bold")
    ax3.set_ylabel("F1-Score"); ax3.set_ylim(0, 1.1)
    ax3.axhline(y=metrics["accuracy"], color="gray", linestyle="--",
                linewidth=1.5, label=f'Accuracy: {metrics["accuracy"]:.2f}')
    ax3.legend(fontsize=9)
    for bar, val in zip(bars, f1_scores):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{val:.2f}", ha="center", va="bottom", fontweight="bold")

    ax4 = fig.add_subplot(gs[1, 1])
    counts     = df_clean["procrastination_level"].value_counts().reindex(friendly_order)
    bar_colors = [LABEL_COLORS[c] for c in friendly_order]
    bars4 = ax4.bar(friendly_order, counts.values, color=bar_colors, edgecolor="white", linewidth=1.5)
    ax4.set_title("Distribución del Dataset por Nivel", fontweight="bold")
    ax4.set_ylabel("Número de estudiantes")
    for bar, val in zip(bars4, counts.values):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 str(val), ha="center", va="bottom", fontweight="bold")

    plt.savefig("dashboard_mlp.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("\n  [✓] Gráficas guardadas en: dashboard_mlp.png")


def calcular_valores_radar(user_values_dict):
    scores = {}
    for dim, cfg in RADAR_DIMS.items():
        raw = sum(user_values_dict.get(k, 0) for k in cfg["keys"])
        normalized = raw / cfg["max"]
        scores[dim] = (1 - normalized) if cfg["invert"] else normalized
    return scores


def generar_radar(user_values_dict, label, save_path=RADAR_PATH):
    scores = calcular_valores_radar(user_values_dict)
    dims   = list(scores.keys())
    vals   = list(scores.values())

    N      = len(dims)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    vals_plot   = vals   + [vals[0]]
    angles_plot = angles + [angles[0]]

    color = LABEL_COLORS[label]
    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#2a2a3e")

    ax.plot(angles_plot, vals_plot, color=color, linewidth=2.5)
    ax.fill(angles_plot, vals_plot, color=color, alpha=0.25)

    ref = [0.5] * N + [0.5]
    ax.plot(angles_plot, ref, color="#94a3b8", linewidth=1, linestyle="--", alpha=0.5)

    ax.set_xticks(angles)
    ax.set_xticklabels(dims, size=8, color="white", fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], size=6, color="#94a3b8")
    ax.tick_params(colors="white")
    ax.spines["polar"].set_color("#3a3a5c")
    ax.grid(color="#3a3a5c", linewidth=0.8)
    ax.set_title(f"Perfil de hábitos · Nivel {label}",
                 color="white", fontsize=10, fontweight="bold", pad=15)
    for angle, val, dim in zip(angles, vals, dims):
        ax.text(angle, val + 0.10, f"{val*100:.0f}%",
                ha="center", va="center", color=color, fontsize=7, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    return save_path


def generar_plan_accion(label, radar_scores):
    sorted_dims = sorted(radar_scores.items(), key=lambda x: x[1])
    dim_debil_1 = sorted_dims[0][0].replace("\n", " ")
    dim_debil_2 = sorted_dims[1][0].replace("\n", " ")

    acciones_por_dim = {
        "Gestión del tiempo": [
            "Usa un planificador diario (papel o app) cada mañana.",
            "Establece bloques de 25 min de estudio con la técnica Pomodoro.",
            "Revisa tus pendientes cada domingo y prioriza 3 tareas clave.",
        ],
        "Hábitos académicos": [
            "Reserva un horario fijo de estudio (mínimo 2 h diarias).",
            "Divide cada tarea grande en pasos de 15 min.",
            "Visita la biblioteca o un espacio de estudio al menos 3 veces por semana.",
        ],
        "Distracciones digitales": [
            "Activa el modo «No molestar» mientras estudias.",
            "Usa Forest, Cold Turkey o Focus@Will para bloquear apps.",
            "Deja el celular en otra habitación durante los bloques de estudio.",
        ],
        "Aplazamiento de tareas": [
            "Comienza siempre por la tarea más pequeña (regla de los 2 min).",
            "Pacta fechas de entrega contigo mismo, con 2 días de margen.",
            "Busca un compañero de estudios para rendir cuentas semanalmente.",
        ],
        "Estrés por procrastinación": [
            "Practica 5 min de respiración consciente antes de estudiar.",
            "Registra en un diario tus avances diarios (refuerzo positivo).",
            "Habla con el servicio de bienestar universitario si el estrés persiste.",
        ],
    }

    base_plans = {
        "Bajo": [
            {"semana": 1, "enfoque": "Consolidar tus fortalezas",
             "acciones": ["Documenta las rutinas que ya te funcionan.",
                          "Comparte tus estrategias con un compañero.",
                          "Fija metas académicas para el semestre."]},
            {"semana": 2, "enfoque": f"Reforzar: {dim_debil_1}",
             "acciones": acciones_por_dim.get(dim_debil_1, [])[:3]},
            {"semana": 3, "enfoque": f"Reforzar: {dim_debil_2}",
             "acciones": acciones_por_dim.get(dim_debil_2, [])[:3]},
            {"semana": 4, "enfoque": "Revisión y ajuste",
             "acciones": ["Evalúa tu progreso con una autoevaluación.",
                          "Ajusta las estrategias que no hayan funcionado.",
                          "Celebra tus logros del mes."]},
        ],
        "Medio": [
            {"semana": 1, "enfoque": "Diagnóstico y organización",
             "acciones": ["Haz una lista de todas tus tareas pendientes.",
                          "Clasifícalas por urgencia e importancia (matriz de Eisenhower).",
                          "Establece un horario semanal de estudio y cúmplelo 5 días."]},
            {"semana": 2, "enfoque": f"Atacar debilidad principal: {dim_debil_1}",
             "acciones": acciones_por_dim.get(dim_debil_1, [])},
            {"semana": 3, "enfoque": f"Trabajar en: {dim_debil_2}",
             "acciones": acciones_por_dim.get(dim_debil_2, [])},
            {"semana": 4, "enfoque": "Hábito + seguimiento",
             "acciones": ["Repite las rutinas más efectivas de las semanas anteriores.",
                          "Comparte tu progreso con un amigo o familiar.",
                          "Planifica el próximo mes con lo aprendido."]},
        ],
        "Alto": [
            {"semana": 1, "enfoque": "Tomar conciencia y reducir daños",
             "acciones": ["Lista todas las tareas atrasadas y sus consecuencias reales.",
                          "Habla hoy con un docente o consejero académico.",
                          "Elimina una distracción digital durante 7 días (desinstala una app)."]},
            {"semana": 2, "enfoque": f"Intervención urgente: {dim_debil_1}",
             "acciones": acciones_por_dim.get(dim_debil_1, [])},
            {"semana": 3, "enfoque": f"Intervención urgente: {dim_debil_2}",
             "acciones": acciones_por_dim.get(dim_debil_2, [])},
            {"semana": 4, "enfoque": "Estabilizar y sostener",
             "acciones": ["Evalúa qué cambios lograste mantener.",
                          "Busca apoyo psicológico si el estrés sigue siendo alto.",
                          "Define 1 solo hábito nuevo para el siguiente mes."]},
        ],
    }
    return base_plans[label]


QUESTIONS = [
    {"key": "study_year",
     "text": "¿En qué año de carrera estás actualmente?",
     "options": list(YEAR_MAP_ES.keys()), "mapping": YEAR_MAP_ES},
    {"key": "socio-economic_background",
     "text": "¿A qué estrato socioeconómico perteneces?",
     "options": list(SOCIO_MAP_ES.keys()), "mapping": SOCIO_MAP_ES},
    {"key": "study_hours_per_week",
     "text": "¿Cuántas horas a la semana dedicas a estudiar por fuera de clases?",
     "options": list(HOURS_MAP_ES.keys()), "mapping": HOURS_MAP_ES},
    {"key": "cgpa",
     "text": "¿En qué rango se encuentra tu promedio académico actual?",
     "options": list(CGPA_MAP_ES.keys()), "mapping": CGPA_MAP_ES},
    {"key": "use_of_time_management",
     "text": "¿Qué tan seguido organizas tu tiempo con agendas, planeadores o calendarios?",
     "options": list(FREQ_MAP_ES.keys()), "mapping": FREQ_MAP_ES},
    {"key": "procrastination_management_training",
     "text": "¿Has tomado algún curso, taller o leído sobre cómo manejar la procrastinación?",
     "options": list(BINARY_MAP_ES.keys()), "mapping": BINARY_MAP_ES},
    {"key": "procrastination_recovery_strategies",
     "text": "Cuando te das cuenta de que has procrastinado, ¿usas alguna estrategia para retomar?",
     "options": list(BINARY_MAP_ES.keys()), "mapping": BINARY_MAP_ES},
    {"key": "hours_spent_on_mobile_non_academic",
     "text": "¿Cuántas horas al día usas el celular para actividades que no son académicas?",
     "options": list(MOBILE_MAP_ES.keys()), "mapping": MOBILE_MAP_ES},
    {"key": "study_session_distractions",
     "text": "¿Con qué frecuencia el celular, redes sociales u otras cosas te interrumpen cuando estudias?",
     "options": list(DIST_MAP_ES.keys()), "mapping": DIST_MAP_ES},
    {"key": "assignment_submission_timing",
     "text": "¿Con qué frecuencia entregas tus trabajos y tareas dentro del plazo?",
     "options": list(SUB_MAP_ES.keys()), "mapping": SUB_MAP_ES},
    {"key": "assignment_delay_frequency",
     "text": "¿Qué tan habitual es que dejes los trabajos o tareas para el último momento?",
     "options": list(FREQ_MAP_ES.keys()), "mapping": FREQ_MAP_ES},
    {"key": "last_minute_exam_preparation",
     "text": "¿Acostumbras estudiar para los exámenes solo cuando ya se acerca la fecha?",
     "options": list(BINARY_MAP_ES.keys()), "mapping": BINARY_MAP_ES},
    {"key": "stress_due_to_procrastination",
     "text": "¿Sientes angustia o presión cuando sabes que tienes pendientes que has estado aplazando?",
     "options": list(STRESS_MAP_ES.keys()), "mapping": STRESS_MAP_ES},
]

QUESTIONS_EXTRA = [
    {"key": "nombre",   "text": "¿Cuál es tu nombre completo?",               "type": "text"},
    {"key": "carrera",  "text": "¿Qué carrera o programa académico estudias?", "type": "text"},
    {"key": "semestre", "text": "¿En qué semestre estás actualmente?",
     "type": "options",
     "options": ["1°", "2°", "3°", "4°", "5°", "6°", "7°", "8°", "9°", "10° o más"]},
    {"key": "dispositivo_distraccion",
     "text": "¿Qué dispositivo o app te distrae más cuando estudias?",
     "type": "options",
     "options": ["Celular / redes sociales", "Computador / videojuegos",
                 "Televisión", "Conversaciones / entorno", "Ninguno en especial"]},
    {"key": "momento_estudio",
     "text": "¿En qué momento del día te concentras mejor para estudiar?",
     "type": "options",
     "options": ["Mañana (6am–12m)", "Tarde (12m–6pm)", "Noche (6pm–12am)", "Madrugada (12am–6am)"]},
]

RECOMENDACIONES = {
    "Bajo": (
        "✅  Nivel BAJO de procrastinación\n"
        "   Tu nivel de procrastinación es bajo. ¡Buen trabajo!\n"
        "   Consejos para mantenerlo:\n"
        "   • Sigue usando tus técnicas de gestión del tiempo.\n"
        "   • Establece metas semanales claras.\n"
        "   • Celebra tus logros para mantener la motivación."
    ),
    "Medio": (
        "⚠️  Nivel MEDIO de procrastinación\n"
        "   Tienes hábitos mixtos. Hay margen de mejora.\n"
        "   Recomendaciones:\n"
        "   • Usa la técnica Pomodoro (25 min estudio / 5 descanso).\n"
        "   • Divide las tareas grandes en pasos pequeños.\n"
        "   • Reduce el uso del móvil durante el estudio.\n"
        "   • Planifica el día anterior qué harás al día siguiente."
    ),
    "Alto": (
        "🔴  Nivel ALTO de procrastinación\n"
        "   La procrastinación está afectando tu rendimiento académico.\n"
        "   Acciones urgentes:\n"
        "   • Busca un compañero de estudio para rendir cuentas.\n"
        "   • Elimina distracciones: usa apps como Forest o Cold Turkey.\n"
        "   • Habla con un consejero académico o psicólogo.\n"
        "   • Comienza con la tarea más pequeña para generar impulso."
    ),
}


def cargar_progreso():
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"historial": [], "racha": 0, "ultimo_dia": None, "nombre": "", "nivel": ""}


def guardar_progreso(data):
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def registrar_dia(habitos_completados, nombre, nivel):
    progreso = cargar_progreso()
    hoy = str(date.today())
    ya_registrado = any(e["fecha"] == hoy for e in progreso["historial"])
    if not ya_registrado:
        score_dia = sum(1 for v in habitos_completados.values() if v)
        progreso["historial"].append({
            "fecha": hoy,
            "habitos": habitos_completados,
            "score": score_dia,
            "total": len(habitos_completados),
        })
        ultimo = progreso.get("ultimo_dia")
        ayer = str(date.fromordinal(date.today().toordinal() - 1))
        if ultimo == ayer:
            progreso["racha"] = progreso.get("racha", 0) + 1
        elif ultimo != hoy:
            progreso["racha"] = 1
        progreso["ultimo_dia"] = hoy
        progreso["nombre"] = nombre
        progreso["nivel"] = nivel
        guardar_progreso(progreso)
    return progreso


def generar_pdf(label, class_proba, answers_model, answers_extra, radar_path, plan):
    nombre      = answers_extra.get("nombre", "Estudiante")
    carrera     = answers_extra.get("carrera", "No especificada")
    semestre    = answers_extra.get("semestre", "No especificado")
    dispositivo = answers_extra.get("dispositivo_distraccion", "No especificado")
    momento     = answers_extra.get("momento_estudio", "No especificado")
    fecha       = datetime.now().strftime("%d/%m/%Y %H:%M")

    nombre_archivo = f"reporte_{nombre.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    doc = SimpleDocTemplate(nombre_archivo, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    COLOR_NIVEL  = {"Bajo": rl_colors.HexColor("#27ae60"),
                    "Medio": rl_colors.HexColor("#e67e22"),
                    "Alto": rl_colors.HexColor("#c0392b")}
    COLOR_HEADER = rl_colors.HexColor("#2c2c54")
    COLOR_FONDO  = rl_colors.HexColor("#f4f6f9")

    styles = getSampleStyleSheet()
    s_titulo    = ParagraphStyle("titulo",   parent=styles["Title"],   fontSize=22,
                                 textColor=COLOR_HEADER, spaceAfter=4, alignment=TA_CENTER)
    s_subtitulo = ParagraphStyle("sub",      parent=styles["Normal"],  fontSize=11,
                                 textColor=rl_colors.HexColor("#7f8c8d"), spaceAfter=2, alignment=TA_CENTER)
    s_seccion   = ParagraphStyle("sec",      parent=styles["Heading2"], fontSize=13,
                                 textColor=COLOR_HEADER, spaceBefore=14, spaceAfter=6)
    s_normal    = ParagraphStyle("norm",     parent=styles["Normal"],  fontSize=10,
                                 leading=16, textColor=rl_colors.HexColor("#2d3436"))
    s_rec       = ParagraphStyle("rec",      parent=styles["Normal"],  fontSize=10,
                                 leading=18, textColor=rl_colors.HexColor("#2d3436"), leftIndent=10)
    s_plan_sem  = ParagraphStyle("plan_sem", parent=styles["Normal"],  fontSize=10,
                                 textColor=COLOR_HEADER, fontName="Helvetica-Bold", spaceBefore=8)
    s_plan_acc  = ParagraphStyle("plan_acc", parent=styles["Normal"],  fontSize=9,
                                 leading=15, textColor=rl_colors.HexColor("#2d3436"), leftIndent=14)

    contenido = []

    contenido.append(Paragraph("Reporte de Procrastinación Académica", s_titulo))
    contenido.append(Paragraph("Modelo MLP — Predictor de Hábitos de Estudio", s_subtitulo))
    contenido.append(Spacer(1, 0.3*cm))
    contenido.append(HRFlowable(width="100%", thickness=2, color=COLOR_HEADER))
    contenido.append(Spacer(1, 0.4*cm))

    contenido.append(Paragraph("Datos del estudiante", s_seccion))
    t_datos = Table(
        [["Nombre", nombre, "Fecha", fecha],
         ["Carrera", carrera, "Semestre", semestre]],
        colWidths=[3.5*cm, 7*cm, 3*cm, 4*cm]
    )
    t_datos.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(0,-1), COLOR_FONDO),
        ("BACKGROUND", (2,0),(2,-1), COLOR_FONDO),
        ("TEXTCOLOR",  (0,0),(0,-1), COLOR_HEADER),
        ("TEXTCOLOR",  (2,0),(2,-1), COLOR_HEADER),
        ("FONTNAME",   (0,0),(0,-1), "Helvetica-Bold"),
        ("FONTNAME",   (2,0),(2,-1), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0),(-1,-1), 9),
        ("GRID",       (0,0),(-1,-1), 0.5, rl_colors.HexColor("#dfe6e9")),
        ("PADDING",    (0,0),(-1,-1), 6),
    ]))
    contenido.append(t_datos)
    contenido.append(Spacer(1, 0.3*cm))

    contenido.append(Paragraph("Resultado del análisis", s_seccion))
    color_nivel = COLOR_NIVEL[label]
    t_result = Table([[
        Paragraph("<b>Nivel de Procrastinación</b>",
                  ParagraphStyle("rh", fontSize=11, textColor=rl_colors.white, alignment=TA_CENTER)),
        Paragraph(f"<b>{label.upper()}</b>",
                  ParagraphStyle("rv", fontSize=20, textColor=rl_colors.white, alignment=TA_CENTER)),
    ]], colWidths=[8*cm, 9.5*cm])
    t_result.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), color_nivel),
        ("PADDING",    (0,0),(-1,-1), 12),
        ("VALIGN",     (0,0),(-1,-1), "MIDDLE"),
    ]))
    contenido.append(t_result)
    contenido.append(Spacer(1, 0.4*cm))

    contenido.append(Paragraph("Probabilidades por nivel", s_seccion))
    prob_data = [["Nivel", "Probabilidad", "Barra"]]
    for nivel in ["Bajo", "Medio", "Alto"]:
        pct  = class_proba[nivel]
        bar_len = int(pct * 30)
        barra = "█" * bar_len + "░" * (30 - bar_len)
        prob_data.append([nivel, f"{pct*100:.1f}%", barra])
    t_prob = Table(prob_data, colWidths=[3.5*cm, 3.5*cm, 10.5*cm])
    t_prob.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,0), COLOR_HEADER),
        ("TEXTCOLOR",  (0,0),(-1,0), rl_colors.white),
        ("FONTNAME",   (0,0),(-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0),(-1,-1), 9),
        ("GRID",       (0,0),(-1,-1), 0.5, rl_colors.HexColor("#dfe6e9")),
        ("PADDING",    (0,0),(-1,-1), 6),
        ("ALIGN",      (1,1),(1,-1), "CENTER"),
    ]))
    contenido.append(t_prob)
    contenido.append(Spacer(1, 0.3*cm))

    if radar_path and os.path.exists(radar_path):
        contenido.append(Paragraph("Perfil de hábitos (gráfica de radar)", s_seccion))
        contenido.append(Paragraph(
            "Cada eje representa una dimensión de tus hábitos de estudio. "
            "Los valores más altos (hacia el exterior) indican mejores hábitos en esa área. "
            "La línea punteada representa el promedio de referencia (50%).", s_normal))
        contenido.append(Spacer(1, 0.2*cm))
        contenido.append(RLImage(radar_path, width=9*cm, height=9*cm))
        contenido.append(Spacer(1, 0.3*cm))

    contenido.append(Paragraph("Plan de acción personalizado (4 semanas)", s_seccion))
    contenido.append(Paragraph(
        "Basado en tus respuestas y los ejes más débiles de tu perfil, "
        "este plan te ayudará a mejorar semana a semana:", s_normal))
    contenido.append(Spacer(1, 0.2*cm))

    for semana_plan in plan:
        contenido.append(Paragraph(f"📅  Semana {semana_plan['semana']}: {semana_plan['enfoque']}", s_plan_sem))
        for accion in semana_plan["acciones"]:
            contenido.append(Paragraph(f"• {accion}", s_plan_acc))
        contenido.append(Spacer(1, 0.15*cm))

    contenido.append(Spacer(1, 0.3*cm))

    contenido.append(Paragraph("Respuestas del cuestionario", s_seccion))
    resp_data = [["#", "Pregunta", "Respuesta"]]
    for i, (q, ans) in enumerate(zip(QUESTIONS, answers_model), 1):
        texto_corto = q["text"][:80] + "..." if len(q["text"]) > 80 else q["text"]
        resp_data.append([str(i), texto_corto, ans])
    t_resp = Table(resp_data, colWidths=[0.8*cm, 12*cm, 4.7*cm])
    t_resp.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,0), COLOR_HEADER),
        ("TEXTCOLOR",  (0,0),(-1,0), rl_colors.white),
        ("FONTNAME",   (0,0),(-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0),(-1,-1), 8),
        ("GRID",       (0,0),(-1,-1), 0.5, rl_colors.HexColor("#dfe6e9")),
        ("VALIGN",     (0,0),(-1,-1), "TOP"),
        ("PADDING",    (0,0),(-1,-1), 5),
    ]))
    contenido.append(t_resp)
    contenido.append(Spacer(1, 0.3*cm))

    contenido.append(Paragraph("Información adicional", s_seccion))
    t_extra = Table(
        [["Principal distracción al estudiar:", dispositivo],
         ["Mejor momento del día para estudiar:", momento]],
        colWidths=[7*cm, 10.5*cm]
    )
    t_extra.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(0,-1), COLOR_FONDO),
        ("FONTNAME",   (0,0),(0,-1), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0),(-1,-1), 9),
        ("TEXTCOLOR",  (0,0),(0,-1), COLOR_HEADER),
        ("GRID",       (0,0),(-1,-1), 0.5, rl_colors.HexColor("#dfe6e9")),
        ("PADDING",    (0,0),(-1,-1), 6),
    ]))
    contenido.append(t_extra)
    contenido.append(Spacer(1, 0.3*cm))

    contenido.append(Paragraph("Recomendaciones personalizadas", s_seccion))
    rec_texto = RECOMENDACIONES[label].replace("✅","").replace("⚠️","").replace("🔴","")
    for linea in rec_texto.strip().split("\n"):
        linea = linea.strip()
        if linea:
            contenido.append(Paragraph(linea, s_rec))
    contenido.append(Spacer(1, 0.5*cm))

    contenido.append(HRFlowable(width="100%", thickness=1, color=rl_colors.HexColor("#dfe6e9")))
    contenido.append(Spacer(1, 0.2*cm))
    contenido.append(Paragraph(
        f"Generado el {fecha} · Modelo MLP — Predictor de Procrastinación Académica",
        ParagraphStyle("pie", fontSize=7, textColor=rl_colors.HexColor("#b2bec3"), alignment=TA_CENTER)
    ))

    doc.build(contenido)
    return nombre_archivo


import tkinter as tk
from tkinter import ttk
from PIL import Image as PILImage, ImageTk

BG         = "#0f0f1a"
BG_CARD    = "#1a1a2e"
BG_CARD2   = "#16213e"
SIDEBAR    = "#12122a"
ACCENT     = "#6c63ff"
ACCENT2    = "#a78bfa"
ACCENT3    = "#38bdf8"
TEXT       = "#e2e8f0"
TEXT_MUTED = "#64748b"
BTN_HOVER  = "#5a52e0"
BORDER     = "#2a2a4a"
SUCCESS    = "#22d3a5"
WARN       = "#f59e0b"
DANGER     = "#f43f5e"


class ProcrastinacionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Predictor de Procrastinación Académica")
        self.geometry("820x700")
        self.minsize(700, 600)
        self.resizable(True, True)
        self.configure(bg=BG)

        self.mlp      = joblib.load(MODEL_PATH)
        self.scaler   = joblib.load(SCALER_PATH)
        self.encoders = joblib.load(ENCODERS_PATH)
        self.le       = self.encoders["label"]

        self.current_q     = 0
        self.answers       = []
        self.extra_answers = {}
        self.phase         = "welcome"
        self.var           = tk.StringVar()
        self.text_var      = tk.StringVar()

        self._label        = None
        self._class_proba  = None
        self._radar_path   = None
        self._plan         = None
        self._user_values_dict = None

        self._show_welcome()

    def _clear(self):
        for w in self.winfo_children():
            w.destroy()
        self.configure(bg=BG)

    def _make_sidebar(self, active="home"):
        sidebar = tk.Frame(self, bg=SIDEBAR, width=64)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Frame(sidebar, bg=SIDEBAR, height=20).pack()

        nav_items = [
            ("🏠", "Inicio", "home"),
            ("📊", "Test", "test"),
            ("📅", "Progreso", "progress"),
        ]

        for icon, label, key in nav_items:
            is_active = (key == active)
            bg_btn = ACCENT if is_active else SIDEBAR
            frame = tk.Frame(sidebar, bg=bg_btn, cursor="hand2")
            frame.pack(fill="x", pady=2, padx=6)
            tk.Label(frame, text=icon, font=("Segoe UI Emoji", 16),
                     bg=bg_btn, fg="white" if is_active else TEXT_MUTED,
                     pady=10).pack()
            tk.Label(frame, text=label, font=("Segoe UI", 7),
                     bg=bg_btn, fg="white" if is_active else TEXT_MUTED).pack(pady=(0, 6))

            def nav_cmd(k=key):
                if k == "home":   self._show_home()
                elif k == "test": self._start_test()
                elif k == "progress": self._show_progress_screen()

            frame.bind("<Button-1>", lambda e, cmd=nav_cmd: cmd())
            for child in frame.winfo_children():
                child.bind("<Button-1>", lambda e, cmd=nav_cmd: cmd())

        return sidebar

    def _show_welcome(self):
        self._clear()

        sidebar = self._make_sidebar("home")
        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)

        canvas = tk.Canvas(main, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        body = tk.Frame(canvas, bg=BG)
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        tk.Frame(body, bg=BG, height=30).pack()

        hero = tk.Frame(body, bg=BG_CARD, padx=40, pady=36,
                        highlightthickness=1, highlightbackground=BORDER)
        hero.pack(fill="x", padx=30, pady=(0, 16))

        tk.Label(hero, text="🎓", font=("Segoe UI Emoji", 40), bg=BG_CARD, fg=ACCENT2).pack()
        tk.Label(hero, text="Predictor de Procrastinación",
                 font=("Segoe UI", 22, "bold"), bg=BG_CARD, fg=TEXT).pack(pady=(8, 4))
        tk.Label(hero, text="Descubre tus hábitos académicos con inteligencia artificial",
                 font=("Segoe UI", 11), bg=BG_CARD, fg=TEXT_MUTED).pack()

        tk.Frame(hero, bg=BORDER, height=1).pack(fill="x", pady=24)

        stats_row = tk.Frame(hero, bg=BG_CARD)
        stats_row.pack(fill="x")
        stats = [("13", "preguntas\ndel test"), ("5", "dimensiones\nanalizadas"),
                 ("4", "semanas de\nplan de acción"), ("1", "reporte PDF\npersonalizado")]
        for val, lbl in stats:
            col = tk.Frame(stats_row, bg=BG_CARD)
            col.pack(side="left", expand=True)
            tk.Label(col, text=val, font=("Segoe UI", 28, "bold"), bg=BG_CARD, fg=ACCENT2).pack()
            tk.Label(col, text=lbl, font=("Segoe UI", 9), bg=BG_CARD,
                     fg=TEXT_MUTED, justify="center").pack()

        cards_row = tk.Frame(body, bg=BG)
        cards_row.pack(fill="x", padx=30, pady=(0, 16))

        features = [
            ("📋", "Cuestionario adaptado", "13 preguntas sobre tus hábitos reales de estudio"),
            ("🧠", "IA entrenada", "Red neuronal (MLP) entrenada con datos reales de universitarios"),
            ("📡", "Radar de hábitos", "Visualiza tus 5 dimensiones de comportamiento académico"),
            ("🗓️", "Plan semanal", "4 semanas de acciones concretas y personalizadas"),
            ("📈", "Progreso diario", "Registra cada día y ve cómo mejoras con el tiempo"),
            ("📄", "Reporte PDF", "Descarga un informe completo con tu análisis"),
        ]

        for i, (icon, title, desc) in enumerate(features):
            row = i // 2
            col = i % 2
            card = tk.Frame(cards_row, bg=BG_CARD, padx=18, pady=16,
                            highlightthickness=1, highlightbackground=BORDER)
            card.grid(row=row, column=col, padx=6, pady=6, sticky="nsew")
            cards_row.columnconfigure(col, weight=1)
            head = tk.Frame(card, bg=BG_CARD)
            head.pack(anchor="w")
            tk.Label(head, text=icon, font=("Segoe UI Emoji", 18), bg=BG_CARD, fg=ACCENT2).pack(side="left")
            tk.Label(head, text=f"  {title}", font=("Segoe UI", 10, "bold"),
                     bg=BG_CARD, fg=TEXT).pack(side="left")
            tk.Label(card, text=desc, font=("Segoe UI", 9), bg=BG_CARD,
                     fg=TEXT_MUTED, wraplength=260, justify="left").pack(anchor="w", pady=(6, 0))

        btn_area = tk.Frame(body, bg=BG)
        btn_area.pack(fill="x", padx=30, pady=(8, 30))
        tk.Button(btn_area, text="  Comenzar el test  →",
                  font=("Segoe UI", 13, "bold"), bg=ACCENT, fg="white",
                  activebackground=BTN_HOVER, activeforeground="white",
                  relief="flat", bd=0, padx=32, pady=12,
                  cursor="hand2", command=self._start_test).pack(side="right")
        tk.Label(btn_area, text="⏱  ~5 minutos · Confidencial",
                 font=("Segoe UI", 9), bg=BG, fg=TEXT_MUTED).pack(side="right", padx=20)

    def _show_home(self):
        self._clear()
        progreso = cargar_progreso()
        nombre = progreso.get("nombre", "") or "Estudiante"
        nivel  = progreso.get("nivel", "")
        racha  = progreso.get("racha", 0)
        historial = progreso.get("historial", [])

        sidebar = self._make_sidebar("home")
        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)

        canvas = tk.Canvas(main, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        body = tk.Frame(canvas, bg=BG)
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        tk.Frame(body, bg=BG, height=20).pack()

        top_row = tk.Frame(body, bg=BG)
        top_row.pack(fill="x", padx=24)

        tk.Label(top_row, text=f"Hola, {nombre} 👋",
                 font=("Segoe UI", 20, "bold"), bg=BG, fg=TEXT).pack(side="left")
        hoy = datetime.now().strftime("%A %d de %B")
        tk.Label(top_row, text=hoy, font=("Segoe UI", 10), bg=BG, fg=TEXT_MUTED).pack(side="right", pady=6)

        tk.Frame(body, bg=BG, height=8).pack()

        stat_row = tk.Frame(body, bg=BG)
        stat_row.pack(fill="x", padx=24)

        nivel_color = LABEL_COLORS.get(nivel, ACCENT2) if nivel else ACCENT2
        dias_total  = len(historial)
        avg_score   = (sum(e["score"] for e in historial) / max(1, dias_total))
        pct_avg     = int((avg_score / len(DAILY_HABITS)) * 100) if DAILY_HABITS else 0

        stat_cards = [
            ("🎯", "Nivel actual", nivel if nivel else "Sin test", nivel_color),
            ("🔥", "Racha actual", f"{racha} día{'s' if racha != 1 else ''}", WARN),
            ("📅", "Días registrados", str(dias_total), ACCENT3),
            ("📊", "Promedio diario", f"{pct_avg}%", SUCCESS),
        ]

        for icon, lbl, val, color in stat_cards:
            card = tk.Frame(stat_row, bg=BG_CARD, padx=16, pady=14,
                            highlightthickness=1, highlightbackground=BORDER)
            card.pack(side="left", expand=True, fill="both", padx=5)
            tk.Label(card, text=icon, font=("Segoe UI Emoji", 20), bg=BG_CARD).pack()
            tk.Label(card, text=val, font=("Segoe UI", 18, "bold"), bg=BG_CARD, fg=color).pack()
            tk.Label(card, text=lbl, font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_MUTED).pack()

        tk.Frame(body, bg=BG, height=16).pack()

        mid_row = tk.Frame(body, bg=BG)
        mid_row.pack(fill="x", padx=24)

        daily_card = tk.Frame(mid_row, bg=BG_CARD, padx=20, pady=18,
                              highlightthickness=1, highlightbackground=BORDER)
        daily_card.pack(side="left", fill="both", expand=True, padx=(0, 8))

        tk.Label(daily_card, text="Check-in de hoy", font=("Segoe UI", 12, "bold"),
                 bg=BG_CARD, fg=TEXT).pack(anchor="w")
        tk.Label(daily_card, text="¿Cuáles hábitos cumpliste hoy?",
                 font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w", pady=(2, 10))

        hoy_str = str(date.today())
        ya_registrado = any(e["fecha"] == hoy_str for e in historial)

        self._habit_vars = {}
        if ya_registrado:
            entrada_hoy = next(e for e in historial if e["fecha"] == hoy_str)
            for h in DAILY_HABITS:
                val_hab = entrada_hoy["habitos"].get(h["key"], False)
                color_h = SUCCESS if val_hab else DANGER
                row_h = tk.Frame(daily_card, bg=BG_CARD)
                row_h.pack(fill="x", pady=3)
                tk.Label(row_h, text=h["icon"], font=("Segoe UI Emoji", 12), bg=BG_CARD).pack(side="left")
                tk.Label(row_h, text=h["text"], font=("Segoe UI", 9), bg=BG_CARD,
                         fg=TEXT, wraplength=280, justify="left").pack(side="left", padx=6)
                tk.Label(row_h, text="✓" if val_hab else "✗",
                         font=("Segoe UI", 12, "bold"), bg=BG_CARD, fg=color_h).pack(side="right")
            tk.Frame(daily_card, bg=BORDER, height=1).pack(fill="x", pady=10)
            score_hoy = entrada_hoy["score"]
            tk.Label(daily_card,
                     text=f"✅  Ya registraste hoy: {score_hoy}/{len(DAILY_HABITS)} hábitos",
                     font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=SUCCESS).pack(anchor="w")
        else:
            for h in DAILY_HABITS:
                var = tk.BooleanVar()
                self._habit_vars[h["key"]] = var
                row_h = tk.Frame(daily_card, bg=BG_CARD)
                row_h.pack(fill="x", pady=3)
                tk.Checkbutton(row_h, text=f'{h["icon"]}  {h["text"]}',
                               variable=var, font=("Segoe UI", 9),
                               bg=BG_CARD, fg=TEXT, selectcolor=ACCENT,
                               activebackground=BG_CARD, activeforeground=ACCENT2,
                               cursor="hand2", anchor="w").pack(fill="x")

            def guardar_dia():
                habitos = {k: v.get() for k, v in self._habit_vars.items()}
                registrar_dia(habitos, nombre, nivel)
                self._show_home()

            tk.Button(daily_card, text="Guardar check-in de hoy  ✓",
                      font=("Segoe UI", 9, "bold"), bg=ACCENT, fg="white",
                      activebackground=BTN_HOVER, relief="flat", bd=0,
                      padx=14, pady=7, cursor="hand2", command=guardar_dia).pack(pady=(12, 0))

        calend_card = tk.Frame(mid_row, bg=BG_CARD, padx=20, pady=18,
                               highlightthickness=1, highlightbackground=BORDER)
        calend_card.pack(side="left", fill="both", padx=(8, 0))

        tk.Label(calend_card, text="Últimos 7 días", font=("Segoe UI", 12, "bold"),
                 bg=BG_CARD, fg=TEXT).pack(anchor="w")
        tk.Label(calend_card, text="Tu actividad reciente",
                 font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w", pady=(2, 12))

        from datetime import timedelta
        hist_dict = {e["fecha"]: e for e in historial}
        for i in range(6, -1, -1):
            day = date.today() - timedelta(days=i)
            day_str = str(day)
            day_label = day.strftime("%a %d")
            entrada = hist_dict.get(day_str)
            row_d = tk.Frame(calend_card, bg=BG_CARD)
            row_d.pack(fill="x", pady=2)
            tk.Label(row_d, text=day_label, font=("Segoe UI", 9),
                     bg=BG_CARD, fg=TEXT, width=8, anchor="w").pack(side="left")
            if entrada:
                score = entrada["score"]
                total = entrada["total"]
                pct   = score / total if total else 0
                bar_color = SUCCESS if pct >= 0.8 else WARN if pct >= 0.4 else DANGER
                track = tk.Frame(row_d, bg="#1e2a3a", height=12, width=120)
                track.pack(side="left", padx=6)
                track.pack_propagate(False)
                tk.Frame(track, bg=bar_color, width=int(120 * pct), height=12).place(x=0, y=0)
                tk.Label(row_d, text=f"{score}/{total}",
                         font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_MUTED).pack(side="left")
            else:
                tk.Label(row_d, text="— sin registro", font=("Segoe UI", 8),
                         bg=BG_CARD, fg=TEXT_MUTED).pack(side="left", padx=6)

        tk.Frame(body, bg=BG, height=16).pack()

        if not nivel:
            cta = tk.Frame(body, bg=BG_CARD2, padx=24, pady=18,
                           highlightthickness=1, highlightbackground=ACCENT)
            cta.pack(fill="x", padx=24, pady=(0, 20))
            tk.Label(cta, text="🚀  Aún no has hecho el test",
                     font=("Segoe UI", 12, "bold"), bg=BG_CARD2, fg=ACCENT2).pack(anchor="w")
            tk.Label(cta, text="Completa el cuestionario para obtener tu nivel de procrastinación y un plan de acción personalizado.",
                     font=("Segoe UI", 9), bg=BG_CARD2, fg=TEXT_MUTED,
                     wraplength=560, justify="left").pack(anchor="w", pady=(4, 12))
            tk.Button(cta, text="Ir al test  →",
                      font=("Segoe UI", 10, "bold"), bg=ACCENT, fg="white",
                      activebackground=BTN_HOVER, relief="flat", bd=0,
                      padx=20, pady=8, cursor="hand2",
                      command=self._start_test).pack(anchor="w")

        elif self._plan:
            plan_card = tk.Frame(body, bg=BG_CARD, padx=24, pady=18,
                                 highlightthickness=1, highlightbackground=BORDER)
            plan_card.pack(fill="x", padx=24, pady=(0, 20))
            tk.Label(plan_card, text="📅  Tu plan activo",
                     font=("Segoe UI", 12, "bold"), bg=BG_CARD, fg=TEXT).pack(anchor="w", pady=(0, 8))
            sem_colors = [SUCCESS, ACCENT3, WARN, DANGER]
            for i, sem in enumerate(self._plan):
                row_s = tk.Frame(plan_card, bg=BG_CARD)
                row_s.pack(fill="x", pady=3)
                dot = tk.Frame(row_s, bg=sem_colors[i % 4], width=8, height=8)
                dot.pack(side="left", padx=(0, 10), pady=4)
                dot.pack_propagate(False)
                tk.Label(row_s, text=f"Semana {sem['semana']}: {sem['enfoque']}",
                         font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT).pack(side="left")

    def _show_progress_screen(self):
        self._clear()
        progreso = cargar_progreso()
        historial = progreso.get("historial", [])
        nombre = progreso.get("nombre", "Estudiante")
        nivel  = progreso.get("nivel", "")
        racha  = progreso.get("racha", 0)

        sidebar = self._make_sidebar("progress")
        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)

        canvas = tk.Canvas(main, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        body = tk.Frame(canvas, bg=BG)
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        tk.Frame(body, bg=BG, height=20).pack()
        tk.Label(body, text="📈  Tu progreso", font=("Segoe UI", 20, "bold"),
                 bg=BG, fg=TEXT).pack(anchor="w", padx=24)
        tk.Label(body, text=f"Historial completo de {nombre}",
                 font=("Segoe UI", 10), bg=BG, fg=TEXT_MUTED).pack(anchor="w", padx=24, pady=(2, 16))

        if not historial:
            empty = tk.Frame(body, bg=BG_CARD, padx=30, pady=40,
                             highlightthickness=1, highlightbackground=BORDER)
            empty.pack(fill="x", padx=24)
            tk.Label(empty, text="📭", font=("Segoe UI Emoji", 36), bg=BG_CARD).pack()
            tk.Label(empty, text="Aún no hay registros diarios",
                     font=("Segoe UI", 13, "bold"), bg=BG_CARD, fg=TEXT).pack(pady=(8, 4))
            tk.Label(empty, text="Ve a Inicio y completa tu check-in diario para comenzar a ver tu progreso.",
                     font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_MUTED,
                     wraplength=400, justify="center").pack()
            return

        sum_scores = [e["score"] / e["total"] * 100 for e in historial]
        fechas     = [e["fecha"] for e in historial]

        chart_card = tk.Frame(body, bg=BG_CARD, padx=20, pady=16,
                              highlightthickness=1, highlightbackground=BORDER)
        chart_card.pack(fill="x", padx=24, pady=(0, 14))
        tk.Label(chart_card, text="Evolución diaria de hábitos (%)",
                 font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT).pack(anchor="w")

        try:
            fig, ax = plt.subplots(figsize=(7, 2.6), facecolor=BG_CARD)
            ax.set_facecolor(BG_CARD)
            x = range(len(sum_scores))
            ax.plot(list(x), sum_scores, color=ACCENT2, linewidth=2.2, marker="o",
                    markersize=5, markerfacecolor=ACCENT, markeredgewidth=0)
            ax.fill_between(list(x), sum_scores, alpha=0.15, color=ACCENT2)
            ax.axhline(y=50, color=TEXT_MUTED, linestyle="--", linewidth=0.8, alpha=0.5)
            ax.set_ylim(0, 105)
            ax.set_xticks(list(x))
            lbl_fechas = [f[-5:] for f in fechas]
            ax.set_xticklabels(lbl_fechas, fontsize=7, color=TEXT_MUTED, rotation=30)
            ax.tick_params(colors=TEXT_MUTED, labelsize=7)
            for spine in ax.spines.values():
                spine.set_color(BORDER)
            ax.yaxis.label.set_color(TEXT_MUTED)
            ax.set_ylabel("%", color=TEXT_MUTED, fontsize=8)
            plt.tight_layout()
            chart_path = "chart_temp.png"
            plt.savefig(chart_path, dpi=120, bbox_inches="tight", facecolor=BG_CARD)
            plt.close()
            img_pil = PILImage.open(chart_path).resize((680, 200), PILImage.LANCZOS)
            self._chart_img = ImageTk.PhotoImage(img_pil)
            tk.Label(chart_card, image=self._chart_img, bg=BG_CARD).pack(pady=(10, 0))
        except Exception:
            tk.Label(chart_card, text="[Gráfica no disponible]",
                     bg=BG_CARD, fg=TEXT_MUTED).pack()

        habit_card = tk.Frame(body, bg=BG_CARD, padx=20, pady=16,
                              highlightthickness=1, highlightbackground=BORDER)
        habit_card.pack(fill="x", padx=24, pady=(0, 14))
        tk.Label(habit_card, text="Cumplimiento por hábito (todos los días)",
                 font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT).pack(anchor="w", pady=(0, 10))

        for h in DAILY_HABITS:
            total_dias = len(historial)
            cumplidos  = sum(1 for e in historial if e["habitos"].get(h["key"], False))
            pct_h = cumplidos / total_dias if total_dias else 0
            bar_color = SUCCESS if pct_h >= 0.8 else WARN if pct_h >= 0.4 else DANGER
            row_h = tk.Frame(habit_card, bg=BG_CARD)
            row_h.pack(fill="x", pady=4)
            tk.Label(row_h, text=h["icon"], font=("Segoe UI Emoji", 11), bg=BG_CARD).pack(side="left")
            tk.Label(row_h, text=h["text"], font=("Segoe UI", 9), bg=BG_CARD,
                     fg=TEXT, width=40, anchor="w").pack(side="left", padx=6)
            track = tk.Frame(row_h, bg="#1e2a3a", height=10, width=180)
            track.pack(side="left", padx=6)
            track.pack_propagate(False)
            tk.Frame(track, bg=bar_color, width=int(180 * pct_h), height=10).place(x=0, y=0)
            tk.Label(row_h, text=f"{int(pct_h*100)}% ({cumplidos}/{total_dias}d)",
                     font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_MUTED).pack(side="left")

        hist_card = tk.Frame(body, bg=BG_CARD, padx=20, pady=16,
                             highlightthickness=1, highlightbackground=BORDER)
        hist_card.pack(fill="x", padx=24, pady=(0, 24))
        tk.Label(hist_card, text="Historial detallado",
                 font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT).pack(anchor="w", pady=(0, 10))

        header_row = tk.Frame(hist_card, bg=BG_CARD2)
        header_row.pack(fill="x")
        for col_txt, w in [("Fecha", 100), ("Hábitos", 80), ("Barra", 200), ("%", 50)]:
            tk.Label(header_row, text=col_txt, font=("Segoe UI", 8, "bold"),
                     bg=BG_CARD2, fg=TEXT_MUTED, width=w//8, anchor="w").pack(side="left", padx=6, pady=4)

        for e in reversed(historial[-20:]):
            score = e["score"]
            total = e["total"]
            pct_e = score / total if total else 0
            bc    = SUCCESS if pct_e >= 0.8 else WARN if pct_e >= 0.4 else DANGER
            row_e = tk.Frame(hist_card, bg=BG_CARD, highlightthickness=1,
                             highlightbackground=BORDER)
            row_e.pack(fill="x", pady=1)
            tk.Label(row_e, text=e["fecha"], font=("Segoe UI", 9),
                     bg=BG_CARD, fg=TEXT, width=12, anchor="w").pack(side="left", padx=6, pady=5)
            tk.Label(row_e, text=f"{score}/{total}", font=("Segoe UI", 9),
                     bg=BG_CARD, fg=TEXT, width=6).pack(side="left")
            track = tk.Frame(row_e, bg="#1e2a3a", height=8, width=160)
            track.pack(side="left", padx=8)
            track.pack_propagate(False)
            tk.Frame(track, bg=bc, width=int(160 * pct_e), height=8).place(x=0, y=0)
            tk.Label(row_e, text=f"{int(pct_e*100)}%", font=("Segoe UI", 8),
                     bg=BG_CARD, fg=bc).pack(side="left")

    def _start_test(self):
        self.phase     = "model"
        self.current_q = 0
        self.answers   = []
        self.extra_answers = {}
        self.var.set("")
        self.text_var.set("")
        self._clear()
        self._build_test_ui()
        self._show_question()

    def _build_test_ui(self):
        sidebar = self._make_sidebar("test")
        self._main_area = tk.Frame(self, bg=BG)
        self._main_area.pack(side="left", fill="both", expand=True)

        prog_frame = tk.Frame(self._main_area, bg=BG, pady=10, padx=24)
        prog_frame.pack(fill="x")
        self.lbl_prog = tk.Label(prog_frame, text="", font=("Segoe UI", 9),
                                  bg=BG, fg=TEXT_MUTED)
        self.lbl_prog.pack(anchor="e")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Custom.Horizontal.TProgressbar",
                         troughcolor=BG_CARD, background=ACCENT, thickness=6, borderwidth=0)
        self.progress = ttk.Progressbar(prog_frame, length=700, mode="determinate",
                                         style="Custom.Horizontal.TProgressbar")
        self.progress.pack(fill="x")

        self.card = tk.Frame(self._main_area, bg=BG_CARD, bd=0,
                              highlightthickness=1, highlightbackground=BORDER)
        self.card.pack(fill="both", expand=True, padx=24, pady=(8, 8))

        top = tk.Frame(self.card, bg=BG_CARD, padx=28, pady=22)
        top.pack(fill="x")
        self.lbl_num = tk.Label(top, text="", font=("Segoe UI", 8, "bold"),
                                 bg=BG_CARD, fg=ACCENT2)
        self.lbl_num.pack(anchor="w")
        self.lbl_q = tk.Label(top, text="", font=("Segoe UI", 13, "bold"),
                               bg=BG_CARD, fg=TEXT, wraplength=580, justify="left")
        self.lbl_q.pack(anchor="w", pady=(4, 0))

        self.bind("<Configure>", self._on_resize)
        tk.Frame(self.card, bg=BORDER, height=1).pack(fill="x", padx=28)

        self.opts_frame = tk.Frame(self.card, bg=BG_CARD, padx=28, pady=16)
        self.opts_frame.pack(fill="both", expand=True)

        nav = tk.Frame(self._main_area, bg=BG, pady=12, padx=24)
        nav.pack(fill="x")
        self.btn_back = tk.Button(
            nav, text="← Anterior", font=("Segoe UI", 10),
            bg=BG_CARD, fg=TEXT_MUTED, activebackground=BG_CARD2,
            activeforeground=TEXT, relief="flat", bd=0, padx=18, pady=8,
            cursor="hand2", command=self._prev
        )
        self.btn_back.pack(side="left")
        self.btn_next = tk.Button(
            nav, text="Siguiente →", font=("Segoe UI", 10, "bold"),
            bg=ACCENT, fg="white", activebackground=BTN_HOVER,
            activeforeground="white", relief="flat", bd=0, padx=22, pady=8,
            cursor="hand2", command=self._next
        )
        self.btn_next.pack(side="right")

    def _on_resize(self, event):
        try:
            self.lbl_q.configure(wraplength=max(300, self.winfo_width() - 180))
        except Exception:
            pass

    def _total_questions(self):
        return len(QUESTIONS) + len(QUESTIONS_EXTRA)

    def _show_question(self):
        total = self._total_questions()

        if self.phase == "model":
            q   = QUESTIONS[self.current_q]
            num = self.current_q + 1
            self.lbl_prog.config(text=f"Pregunta {num} de {total}")
            self.progress["value"] = int((num / total) * 100)
            self.lbl_num.config(text=f"CUESTIONARIO  ·  {num} / {len(QUESTIONS)}")
            self.lbl_q.config(text=q["text"])

            for w in self.opts_frame.winfo_children():
                w.destroy()

            prev = self.answers[self.current_q] if self.current_q < len(self.answers) else None
            self.var.set(prev if prev else "")

            for opt in q["options"]:
                tk.Radiobutton(
                    self.opts_frame, text=opt, variable=self.var, value=opt,
                    font=("Segoe UI", 11), bg=BG_CARD, fg=TEXT,
                    selectcolor=ACCENT, activebackground=BG_CARD,
                    activeforeground=ACCENT2, anchor="w", pady=5, cursor="hand2"
                ).pack(fill="x", pady=2)
        else:
            idx = self.current_q - len(QUESTIONS)
            q   = QUESTIONS_EXTRA[idx]
            num = self.current_q + 1
            self.lbl_prog.config(text=f"Pregunta {num} de {total}  ·  Datos para el reporte")
            self.progress["value"] = int((num / total) * 100)
            self.lbl_num.config(text=f"DATOS ADICIONALES  ·  {idx+1} / {len(QUESTIONS_EXTRA)}")
            self.lbl_q.config(text=q["text"])

            for w in self.opts_frame.winfo_children():
                w.destroy()

            prev = self.extra_answers.get(q["key"], "")
            if q["type"] == "text":
                self.text_var.set(prev)
                entry = tk.Entry(self.opts_frame, textvariable=self.text_var,
                                 font=("Segoe UI", 12), bg="#2a2a4a", fg=TEXT,
                                 insertbackground=TEXT, relief="flat",
                                 highlightthickness=1, highlightbackground=ACCENT)
                entry.pack(fill="x", pady=8, ipady=8)
                entry.focus_set()
            else:
                self.var.set(prev if prev else "")
                for opt in q["options"]:
                    tk.Radiobutton(
                        self.opts_frame, text=opt, variable=self.var, value=opt,
                        font=("Segoe UI", 11), bg=BG_CARD, fg=TEXT,
                        selectcolor=ACCENT, activebackground=BG_CARD,
                        activeforeground=ACCENT2, anchor="w", pady=5, cursor="hand2"
                    ).pack(fill="x", pady=2)

        is_last = (self.current_q == self._total_questions() - 1)
        self.btn_back.config(state="normal" if self.current_q > 0 else "disabled")
        self.btn_next.config(text="Ver resultado →" if is_last else "Siguiente →")

    def _next(self):
        if self.phase == "model":
            selected = self.var.get()
            if not selected:
                self._shake(self.card); return
            if self.current_q < len(self.answers):
                self.answers[self.current_q] = selected
            else:
                self.answers.append(selected)
            self.current_q += 1
            if self.current_q >= len(QUESTIONS):
                self.phase = "extra"
            self._show_question()
        else:
            idx = self.current_q - len(QUESTIONS)
            q   = QUESTIONS_EXTRA[idx]
            if q["type"] == "text":
                val = self.text_var.get().strip()
                if not val:
                    self._shake(self.card); return
                self.extra_answers[q["key"]] = val
            else:
                selected = self.var.get()
                if not selected:
                    self._shake(self.card); return
                self.extra_answers[q["key"]] = selected

            if self.current_q < self._total_questions() - 1:
                self.current_q += 1
                self._show_question()
            else:
                self._show_result()

    def _prev(self):
        if self.current_q > 0:
            if self.phase == "extra":
                idx = self.current_q - len(QUESTIONS)
                q   = QUESTIONS_EXTRA[idx]
                if q["type"] == "text":
                    self.extra_answers[q["key"]] = self.text_var.get().strip()
                else:
                    self.extra_answers[q["key"]] = self.var.get()
                if self.current_q == len(QUESTIONS):
                    self.phase = "model"
            else:
                if self.current_q < len(self.answers):
                    self.answers[self.current_q] = self.var.get()
            self.current_q -= 1
            self._show_question()

    def _shake(self, widget):
        x0 = widget.winfo_x()
        for dx in [8, -8, 6, -6, 4, -4, 0]:
            widget.place(x=x0 + dx)
            widget.update()
            self.after(30)
        widget.place_forget()
        widget.pack(fill="both", expand=True, padx=24, pady=(8, 8))

    def _show_result(self):
        user_values = [float(q["mapping"][self.answers[i]])
                       for i, q in enumerate(QUESTIONS)]
        X_user   = np.array(user_values).reshape(1, -1)
        X_scaled = self.scaler.transform(X_user)
        pred_idx = self.mlp.predict(X_scaled)[0]
        proba    = self.mlp.predict_proba(X_scaled)[0]
        label    = self.le.inverse_transform([pred_idx])[0]
        class_proba = {self.le.inverse_transform([i])[0]: p for i, p in enumerate(proba)}

        user_values_dict = {q["key"]: float(q["mapping"][self.answers[i]])
                            for i, q in enumerate(QUESTIONS)}

        radar_path   = generar_radar(user_values_dict, label, RADAR_PATH)
        radar_scores = calcular_valores_radar(user_values_dict)
        plan         = generar_plan_accion(label, radar_scores)

        self._label        = label
        self._class_proba  = class_proba
        self._radar_path   = radar_path
        self._plan         = plan
        self._user_values_dict = user_values_dict

        nombre = self.extra_answers.get("nombre", "Estudiante")
        progreso = cargar_progreso()
        progreso["nombre"] = nombre
        progreso["nivel"]  = label
        guardar_progreso(progreso)

        self._clear()
        self.unbind("<Configure>")

        nivel_color = LABEL_COLORS[label]

        sidebar = self._make_sidebar("home")
        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)

        canvas = tk.Canvas(main, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        body = tk.Frame(canvas, bg=BG)
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        tk.Frame(body, bg=BG, height=16).pack()

        result_hero = tk.Frame(body, bg=BG_CARD, padx=30, pady=24,
                               highlightthickness=2, highlightbackground=nivel_color)
        result_hero.pack(fill="x", padx=24, pady=(0, 14))

        tk.Label(result_hero, text=f"¡Test completado, {nombre}!",
                 font=("Segoe UI", 16, "bold"), bg=BG_CARD, fg=TEXT).pack(anchor="w")
        tk.Label(result_hero, text="Tu nivel de procrastinación académica es:",
                 font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w", pady=(4, 10))
        tk.Label(result_hero, text=label.upper(),
                 font=("Segoe UI", 42, "bold"), bg=BG_CARD, fg=nivel_color).pack(anchor="w")

        tk.Frame(result_hero, bg=BORDER, height=1).pack(fill="x", pady=16)

        prob_row = tk.Frame(result_hero, bg=BG_CARD)
        prob_row.pack(fill="x")
        for n in ["Bajo", "Medio", "Alto"]:
            pct  = class_proba[n]
            clr  = LABEL_COLORS[n]
            col  = tk.Frame(prob_row, bg=BG_CARD)
            col.pack(side="left", expand=True)
            track = tk.Frame(col, bg="#1e2a3a", height=6, width=180)
            track.pack()
            track.pack_propagate(False)
            tk.Frame(track, bg=clr, width=int(180 * pct), height=6).place(x=0, y=0)
            tk.Label(col, text=f"{n} {pct*100:.0f}%", font=("Segoe UI", 8),
                     bg=BG_CARD, fg=clr).pack(pady=(3, 0))

        nb = ttk.Notebook(body)
        style = ttk.Style(self)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG_CARD, foreground=TEXT_MUTED,
                        padding=[14, 6], font=("Segoe UI", 9, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", nivel_color)],
                  foreground=[("selected", "white")])
        nb.pack(fill="both", expand=True, padx=24, pady=(0, 8))

        tab1 = tk.Frame(nb, bg=BG_CARD, padx=20, pady=14)
        nb.add(tab1, text="  Recomendaciones  ")
        rec_texto = RECOMENDACIONES[label].replace("✅","").replace("⚠️","").replace("🔴","")
        for linea in rec_texto.strip().split("\n"):
            linea = linea.strip()
            if linea:
                tk.Label(tab1, text=linea, font=("Segoe UI", 10), bg=BG_CARD,
                         fg=TEXT, justify="left", wraplength=540, anchor="w").pack(anchor="w", pady=2)

        tab2 = tk.Frame(nb, bg=BG_CARD, padx=20, pady=14)
        nb.add(tab2, text="  Radar de hábitos  ")
        tk.Label(tab2,
                 text="Cada eje muestra qué tan bien estás en esa dimensión. Más hacia afuera = mejor.",
                 font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_MUTED, wraplength=520).pack(anchor="w", pady=(0, 10))
        try:
            img_pil = PILImage.open(radar_path).resize((340, 340), PILImage.LANCZOS)
            self._radar_img = ImageTk.PhotoImage(img_pil)
            tk.Label(tab2, image=self._radar_img, bg=BG_CARD).pack()
        except Exception:
            tk.Label(tab2, text="[Radar disponible en el PDF]",
                     bg=BG_CARD, fg=TEXT_MUTED).pack(pady=20)

        tab3_outer = tk.Frame(nb, bg=BG_CARD)
        nb.add(tab3_outer, text="  Plan de acción  ")
        canv3 = tk.Canvas(tab3_outer, bg=BG_CARD, highlightthickness=0)
        sc3   = ttk.Scrollbar(tab3_outer, orient="vertical", command=canv3.yview)
        tab3  = tk.Frame(canv3, bg=BG_CARD, padx=20, pady=14)
        tab3.bind("<Configure>", lambda e: canv3.configure(scrollregion=canv3.bbox("all")))
        canv3.create_window((0, 0), window=tab3, anchor="nw")
        canv3.configure(yscrollcommand=sc3.set)
        canv3.pack(side="left", fill="both", expand=True)
        sc3.pack(side="right", fill="y")

        tk.Label(tab3, text="Tu plan de mejora — 4 semanas",
                 font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT).pack(anchor="w", pady=(0, 10))
        sem_colors_plan = [SUCCESS, ACCENT3, WARN, DANGER]
        for i, semana_plan in enumerate(plan):
            s_c = sem_colors_plan[i % len(sem_colors_plan)]
            sf  = tk.Frame(tab3, bg=BG_CARD, highlightthickness=1, highlightbackground=s_c)
            sf.pack(fill="x", pady=5)
            tr  = tk.Frame(sf, bg=s_c, padx=10, pady=6)
            tr.pack(fill="x")
            tk.Label(tr, text=f"📅  Semana {semana_plan['semana']}: {semana_plan['enfoque']}",
                     font=("Segoe UI", 10, "bold"), bg=s_c, fg="white").pack(anchor="w")
            af = tk.Frame(sf, bg=BG_CARD, padx=14, pady=8)
            af.pack(fill="x")
            for accion in semana_plan["acciones"]:
                tk.Label(af, text=f"• {accion}", font=("Segoe UI", 9),
                         bg=BG_CARD, fg=TEXT, wraplength=500, justify="left", anchor="w").pack(anchor="w", pady=2)

        btn_frame = tk.Frame(body, bg=BG, pady=10, padx=24)
        btn_frame.pack(fill="x")

        tk.Button(btn_frame, text="🏠  Ir al inicio",
                  font=("Segoe UI", 10, "bold"), bg=nivel_color, fg="white",
                  activebackground=BTN_HOVER, activeforeground="white",
                  relief="flat", bd=0, padx=20, pady=8,
                  cursor="hand2", command=self._show_home).pack(side="right")

        self.btn_pdf = tk.Button(btn_frame, text="📄  Descargar PDF",
                  font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=TEXT,
                  activebackground=BG_CARD2, activeforeground=TEXT,
                  relief="flat", bd=0, padx=20, pady=8,
                  cursor="hand2", command=self._generar_pdf)
        self.btn_pdf.pack(side="right", padx=(0, 10))

        tk.Button(btn_frame, text="🔄  Repetir test",
                  font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_MUTED,
                  activebackground=BG_CARD2, relief="flat", bd=0,
                  padx=16, pady=8, cursor="hand2",
                  command=self._restart).pack(side="left")

    def _generar_pdf(self):
        self.btn_pdf.config(text="⏳  Generando...", state="disabled")
        self.update()
        try:
            archivo = generar_pdf(
                self._label, self._class_proba,
                self.answers, self.extra_answers,
                self._radar_path, self._plan,
            )
            self.btn_pdf.config(text=f"✅  Guardado: {archivo}", state="normal")
        except Exception as e:
            self.btn_pdf.config(text=f"❌  Error: {str(e)[:40]}", state="normal")

    def _restart(self):
        self.current_q     = 0
        self.answers       = []
        self.extra_answers = {}
        self.phase         = "welcome"
        self.var.set("")
        self.text_var.set("")
        self._show_welcome()


def main():
    print("\n" + "═"*55)
    print("  MLP - PROCRASTINATION PREDICTOR")
    print("═"*55)

    csv_path = DATA_PATH
    if not os.path.exists(csv_path):
        possible = [f for f in os.listdir(".")
                    if "procrastination" in f.lower() and f.endswith(".csv")]
        if possible:
            csv_path = possible[0]
        else:
            raise FileNotFoundError(f"No se encontró el dataset '{DATA_PATH}'.")

    print(f"\n[1/3] Cargando dataset: {csv_path}")
    X, y, labels_text, encoders, df_clean = load_and_preprocess(csv_path)
    print(f"      → {X.shape[0]} registros | {X.shape[1]} features | 3 clases")

    print("\n[2/3] Entrenando modelo MLP...")
    mlp, scaler, metrics = train_model(X, y, encoders)

    print("\n[3/3] Generando visualizaciones...")
    plot_results(metrics, encoders, df_clean)

    print("\n  Abriendo interfaz gráfica...\n")
    app = ProcrastinacionApp()
    app.mainloop()


if __name__ == "__main__":
    main()