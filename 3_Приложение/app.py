from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

path = Path(__file__).resolve().parents[1] / "2_Модели" / "B" / "model.joblib"
if not path.exists():
    st.error("Сначала выполни блокнот до пункта 2.6")
    st.stop()
model = joblib.load(path)
cols = list(model.feature_names_in_)
nums = model.named_steps["prep"].transformers[0][2]
home, page = st.tabs(["Главная", "Прогноз"])
with home:
    st.title("Распознавание активности")
    st.write("Каждая строка содержит измерения датчиков за один интервал.")
    st.write("Модель", type(model.named_steps["model"]).__name__)
    st.write("Поля", ", ".join(cols))
    st.write("Возможные ответы", ", ".join(map(str, model.classes_)))
with page:
    st.header("Какое это занятие?")
    f = st.file_uploader("Выберите CSV в UTF-8 с разделителем запятая", type="csv")
    if f:
        try:
            df = pd.read_csv(f, na_values=["?"])
            df.columns = df.columns.str.strip()
            missing = set(cols) - set(df.columns)
            if missing:
                st.error("Нет полей " + ", ".join(sorted(missing)))
                st.stop()
            x = df[cols].copy()
            for col in nums:
                x[col] = pd.to_numeric(x[col])
            for col in set(cols) - set(nums):
                x[col] = x[col].map(str, na_action="ignore")
            if x.empty or x.isna().all(axis=1).any():
                st.error("Проверь пустые записи")
                st.stop()
            st.dataframe(df.head())
            if st.button("Получить прогноз"):
                df["Прогноз"] = model.predict(x)
                st.dataframe(df)
                st.download_button("Скачать CSV", df.to_csv(index=False).encode("utf-8-sig"),
                                   "predictions.csv", "text/csv")
        except (ValueError, UnicodeError) as error:
            st.error(f"Проверь формат файла и числа. {error}")
