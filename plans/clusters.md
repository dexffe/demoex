# Кластеризация • какие группы встречаются?

**Билет:** «Разделить клиентов по сумме и частоте покупок». Правильных названий групп в файле нет. Открой новый блокнот, загрузи df по [инструкции](README.md), вставь ячейку ниже и замени имена двух признаков.

```python
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline

cols = ["amount", "visits"]
X = df[cols].dropna(how="all").copy()
prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
Z = prep.fit_transform(X)
scores = {}
for k in range(2, min(6, len(X))):
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Z)
    if len(set(labels)) == k:
        scores[k] = silhouette_score(Z, labels)
print(scores)
if not scores:
    raise ValueError("Для сравнения нужны разные наблюдения и хотя бы три строки")
k = max(scores, key=scores.get)
X["group"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Z)
print(X.groupby("group")[cols].mean())
print(X["group"].value_counts())
X.to_csv("groups.csv", index=True)
```

1. Если одна колонка в рублях, а вторая в штуках, масштабирование даёт им сопоставимый вес. Используй признаки, которые описывают поведение. Исключи номер клиента из расчёта расстояний.
2. Если число групп задано, обучи с этим k. Если просят подобрать, сравни оценки выше. Силуэт ближе к 1 означает более выраженное разделение, около нуля — группы перекрываются.
3. Сравни размеры групп и средние в исходных единицах. Если у группы мало визитов и высокий чек, так и назови её. Номера групп условны.
4. Сдай groups.csv, таблицу размеров и средних, график двух признаков с цветом по группе. Для графика выполни `X.plot.scatter(x=cols[0], y=cols[1], c="group", colormap="viridis")`. В выводе опиши два конкретных различия между группами.
