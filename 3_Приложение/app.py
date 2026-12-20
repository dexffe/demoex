from pathlib import Path
import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Риск задолженности", page_icon="▰", layout="wide")
MODEL_PATH = Path(__file__).with_name("B_56_model.joblib")

@st.cache_resource
def load_model(path):
    saved = joblib.load(path)
    return saved["model"], saved

st.title("Рекомендательная система кредитного риска")
st.caption("Оценка вероятности проблемной задолженности по данным клиента")

about, predict = st.tabs(["О данных и модели", "Получить прогноз"])

if not MODEL_PATH.exists():
    st.error("Не найден файл B_56_model.joblib. Скопируйте сюда артефакт, сохранённый в модуле В.")
    st.stop()

model, saved = load_model(MODEL_PATH)
columns = saved["feature_columns"]

with about:
    st.subheader("Данные")
    st.write(
        "Модель обучена на кредитных данных из модуля А. Входной CSV должен содержать "
        f"**{len(columns)} подготовленных признаков** с заголовками из обучающей выборки. "
        "Одна строка соответствует одному клиенту. Целевая метка и поля, раскрывающие "
        "платёжное поведение после выдачи кредита, во входной файл не включаются."
    )
    st.subheader("Как формируется прогноз")
    st.write(
        "Используется ExtraTreesClassifier. Для каждого клиента модель возвращает класс и "
        "оценку вероятности класса 1 (проблемная задолженность). Это оценка модели, "
        "а не решение о выдаче кредита."
    )
    metrics = saved.get("test_metrics", {})
    if metrics:
        st.subheader("Проверка модели на отложенной выборке")
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        c2.metric("F1 проблемного класса", f"{metrics.get('f1_class_1', 0):.3f}")
        c3.metric("Weighted accuracy", f"{metrics.get('weighted_accuracy', 0):.3f}")

with predict:
    st.subheader("Загрузите подготовленные данные клиента")
    st.write("Формат: CSV, одна строка на клиента, разделитель — запятая, признаки — числовые.")
    template = pd.DataFrame([np.zeros(len(columns), dtype=float)], columns=columns)
    st.download_button("Скачать CSV-шаблон", template.to_csv(index=False).encode("utf-8-sig"),
                       file_name="client_template.csv", mime="text/csv")
    file = st.file_uploader("Файл с признаками", type=["csv"])
    if file is not None:
        try:
            data = pd.read_csv(file)
            missing = [col for col in columns if col not in data.columns]
            extra = [col for col in data.columns if col not in columns]
            if missing:
                st.error(f"В файле нет обязательных столбцов: {', '.join(missing[:8])}" + (" …" if len(missing) > 8 else ""))
            elif extra:
                st.error(f"В файле есть лишние столбцы: {', '.join(extra[:8])}" + (" …" if len(extra) > 8 else ""))
            elif data.empty:
                st.error("В файле нет строк для прогноза.")
            else:
                data = data[columns].apply(pd.to_numeric, errors="coerce")
                if data.isna().any().any():
                    st.error("Есть пустые или нечисловые значения. Проверьте файл и загрузите его снова.")
                else:
                    st.dataframe(data.head(10), use_container_width=True)
                    if st.button("Рассчитать риск", type="primary"):
                        result = data.copy()
                        result["Прогноз"] = model.predict(data).astype(int)
                        result["Вероятность риска"] = model.predict_proba(data)[:, 1].round(4)
                        result["Заключение"] = np.where(
                            result["Прогноз"] == 1,
                            "Повышенный риск задолженности",
                            "Низкий риск задолженности",
                        )
                        st.subheader("Заключение")
                        st.dataframe(result[["Прогноз", "Вероятность риска", "Заключение"]], use_container_width=True)
                        st.download_button(
                            "Скачать результат CSV",
                            result.to_csv(index=False).encode("utf-8-sig"),
                            file_name="credit_risk_predictions.csv",
                            mime="text/csv",
                        )
        except (UnicodeError, pd.errors.ParserError, ValueError) as error:
            st.error(f"Не удалось прочитать CSV: {error}")
