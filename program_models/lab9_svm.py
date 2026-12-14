"""Задание 9. Классификация жилья методом опорных векторов.

1. Данные UCI: https://archive.ics.uci.edu/dataset/477/real+estate+valuation
2. Установка: python -m pip install numpy pandas openpyxl matplotlib scikit-learn
3. Пути: python -m pip show scikit-learn и python -c "import sys; print(sys.executable)"
"""

# 4. Импорт библиотек и классов.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

print("4. Библиотеки для построения SVM загружены.")

# 5. Чтение таблицы из папки программы или каталога datasets.
here = Path(__file__).resolve().parent
name = "Real estate valuation data set.xlsx"
path = here / name
if not path.exists():
    path = here.parent / "datasets" / name
df = pd.read_excel(path)
price = "Y house price of unit area"
features = [col for col in df if col.startswith("X")]
labels = dict(zip(features + [price], ["X1", "X2", "X3", "X4", "X5", "X6", "Y"]))
print("\n5. Размер исходной таблицы:", df.shape)
print(df.rename(columns=labels).head(10).to_string(index=False))

# 6. Пропуски и выбросы. Правила отбора те же, что в заданиях 7 и 8.
columns = features + [price]
print("\n6. Пропуски по полям:")
print(df.rename(columns=labels).isna().sum().to_string())
print("Полных дубликатов:", df.duplicated().sum())
data = df.dropna(subset=columns).copy()
q1, q3 = data[columns].quantile(0.25), data[columns].quantile(0.75)
iqr = q3 - q1
outside = (data[columns] < q1 - 1.5 * iqr) | (data[columns] > q3 + 1.5 * iqr)
print("Выбросы по полям:")
print(outside.rename(columns=labels).sum().to_string())
print("Строк с выбросами:", outside.any(axis=1).sum())
data = data.loc[~outside.any(axis=1)].copy()
print("Осталось объектов:", len(data))

# 7. Корреляции Пирсона и определение классов в отобранной совокупности.
print("\n7. Матрица корреляции:")
print(data[columns].rename(columns=labels).corr().round(3).to_string())
threshold = data[price].median()
y = (data[price] > threshold).astype(int)
X = data[features]
print("Медиана цены:", threshold)
print("Число объектов в классах:", y.value_counts().sort_index().to_dict())

# 8. Отложим четверть объектов для итоговой оценки.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=9, stratify=y
)
print("\n8. Обучающая выборка:", X_train.shape, "Тестовая:", X_test.shape)
print("Классы на обучении:", y_train.value_counts().sort_index().to_dict())
print("Классы на тесте:", y_test.value_counts().sort_index().to_dict())

# 9. Показываем два фактора, но обучаем SVM по всем шести.
fig, ax = plt.subplots(figsize=(9, 5))
for cls, color in [(0, "#2267a3"), (1, "#c34426")]:
    group = X_train.loc[y_train == cls]
    ax.scatter(group.iloc[:, 2], group.iloc[:, 3], c=color, alpha=0.7,
               label=f"Класс {cls}", s=30)
ax.set(xlabel="Расстояние до метро, м", ylabel="Число магазинов рядом",
       title="Распределение жилья в обучающей выборке")
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(here / "lab9_p9_scatter.png", dpi=160)
print("\n9. Сохранено облако точек lab9_p9_scatter.png")

# 10. Убеждаемся, что в обучающие признаки не попали цена и номер сделки.
factors = data.drop(columns=["No", price])
assert factors.equals(X) and X_train.index.intersection(X_test.index).empty
print("\n10. Факторы:", list(factors.rename(columns=labels)))
print("Размеры X и y:", X.shape, y.shape)
print("Цена и номер записи исключены. Выборки не пересекаются.")

# 11. Масштабирование выполняется заново внутри каждого блока проверки.
pipeline = make_pipeline(StandardScaler(), SVC())
costs = [0.1, 1, 10, 100]
grid = [
    {"svc__kernel": ["linear"], "svc__C": costs},
    {"svc__kernel": ["rbf"], "svc__C": costs, "svc__gamma": [0.01, 0.1, 1]},
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=9)
search = GridSearchCV(pipeline, grid, cv=cv, scoring="accuracy", refit=True)
search.fit(X_train, y_train)
model = search.best_estimator_
svc = model.named_steps["svc"]
print("\n11. Средняя точность по пяти блокам:")
results = search.cv_results_
for param, avg in zip(results["params"], results["mean_test_score"]):
    print(f"{param['svc__kernel']:6}  C={param['svc__C']:5}  "
          f"gamma={param.get('svc__gamma', '-')}  accuracy={avg:.4f}")
print("Итоговая модель:", svc)
print("Точность на кросс-валидации:", round(search.best_score_, 4))
print("Точность на обучении:", round(model.score(X_train, y_train), 4))
print("Опорные векторы по классам:", svc.n_support_)

# 12. Оценка на тесте. Для ROC-AUC используем непрерывную оценку SVM.
pred = model.predict(X_test)
score = model.decision_function(X_test)
mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)
print(f"\n12. MAE = {mae:.4f}, MSE = {mse:.4f}, RMSE = {np.sqrt(mse):.4f}")
print(f"Accuracy = {accuracy_score(y_test, pred):.4f}")
print(f"ROC-AUC = {roc_auc_score(y_test, score):.4f}")
print("Матрица ошибок (строки — факт, столбцы — прогноз):")
print(confusion_matrix(y_test, pred, labels=[0, 1]))
print(classification_report(y_test, pred, digits=3))

# Распределение оценок позволяет увидеть ошибки по обе стороны от нуля.
fig, ax = plt.subplots(figsize=(9, 4))
bins = np.linspace(-max(abs(score)), max(abs(score)), 25)
for cls, color in [(0, "#2267a3"), (1, "#c34426")]:
    ax.hist(score[y_test.to_numpy() == cls], bins=bins, alpha=0.7,
            color=color, label=f"Истинный класс {cls}", edgecolor="white")
ax.axvline(0, color="black", linestyle="--", label="Граница решения")
ax.set(xlabel="Значение решающей функции SVM", ylabel="Количество объектов",
       title="Прогнозы для тестовой выборки")
ax.legend()
fig.tight_layout()
fig.savefig(here / "lab9_p12_scores.png", dpi=160)

# 13. Сопоставим корректное решение и ошибку на двух реальных сделках.
correct = pred == y_test.to_numpy()
positions = [np.flatnonzero(correct)[0]]
positions.append(np.flatnonzero(~correct)[0] if not correct.all() else 1)
sample = X_test.iloc[positions]
comparison = data.loc[sample.index, ["No", price]].rename(columns={price: "Цена"})
comparison["Факт"] = y_test.loc[sample.index]
comparison["Прогноз"] = pred[positions]
comparison["Оценка SVM"] = score[positions]
print("\n13. Характеристики двух объектов:")
print(sample.rename(columns=labels).to_string(index=False))
print(comparison.round(4).to_string(index=False))
print("Положительная оценка соответствует классу 1, отрицательная — классу 0.")

# 14. Полный код приведён в приложениях к отчёту.
# 15–16. К отчёту прилагаются этот файл и исходная таблица Excel.
if plt.get_backend().lower() != "agg":
    plt.show()

