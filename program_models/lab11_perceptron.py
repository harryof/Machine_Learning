"""Задание 11. Классификация жилья однослойным персептроном.

1. Данные UCI: https://archive.ics.uci.edu/dataset/477/real+estate+valuation
2. Установка: python -m pip install numpy pandas openpyxl matplotlib scikit-learn
3. Пути: python -m pip show scikit-learn и python -c "import sys; print(sys.executable)"
"""

# 4. Импорт библиотек и классов.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("4. Библиотеки для обучения персептрона загружены.")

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

# 6. Резервируем тест до определения границ выбросов и классов.
columns = features + [price]
print("\n6. Пропуски по полям:")
print(df.rename(columns=labels).isna().sum().to_string())
print("Полных дубликатов:", df.duplicated().sum())
data, holdout = train_test_split(df.dropna(subset=columns), test_size=0.2, random_state=9)
q1, q3 = data[columns].quantile(0.25), data[columns].quantile(0.75)
iqr = q3 - q1
outside = (data[columns] < q1 - 1.5 * iqr) | (data[columns] > q3 + 1.5 * iqr)
print("Выбросы по полям:")
print(outside.rename(columns=labels).sum().to_string())
print("Строк с выбросами:", outside.any(axis=1).sum())
data = data.loc[~outside.any(axis=1)].copy()
print("После очистки обучения:", len(data))

# 7. Корреляции Пирсона и определение классов в отобранной совокупности.
print("\n7. Матрица корреляции:")
print(data[columns].rename(columns=labels).corr().round(3).to_string())
threshold = data[price].median()
y = (data[price] > threshold).astype(int)
X = data[features]
print("Медиана цены:", threshold)
print("Число объектов в классах:", y.value_counts().sort_index().to_dict())

# 8. Формируем X и y для частей, разделённых в пункте 6.
X_train, y_train = X, y
X_test = holdout[features]
y_test = (holdout[price] > threshold).astype(int)
print("\n8. Обучающая выборка:", X_train.shape, "Тестовая:", X_test.shape)
print("Классы на обучении:", y_train.value_counts().sort_index().to_dict())
print("Классы на тесте:", y_test.value_counts().sort_index().to_dict())

# 9. Показываем два фактора, но обучаем персептрон по всем шести.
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
fig.savefig(here / "lab11_p9_scatter.png", dpi=160)
print("\n9. Сохранено облако точек lab11_p9_scatter.png")

# 10. Однослойный персептрон с шестью входами и одним выходом.
# 10.1. Параметры стандартизации вычисляем только на обучающей части.
scaler = StandardScaler()
train = scaler.fit_transform(X_train)
test = scaler.transform(X_test)
target = y_train.to_numpy()


# 10.2. Пороговая функция: значение на границе относим к классу 1.
def predict(x, weights, bias):
    return (x @ weights + bias >= 0).astype(int)


# 10.3. После каждой эпохи сохраняем веса, если ошибок стало меньше.
def fit_perceptron(x, y, epochs=100, rate=0.01, seed=9):
    rng = np.random.default_rng(seed)
    w = np.zeros(x.shape[1])
    b = 0.0
    history = []
    best_errors = len(y) + 1
    for epoch in range(1, epochs + 1):
        for i in rng.permutation(len(y)):
            error = y[i] - predict(x[i], w, b)
            if error != 0:
                w += rate * error * x[i]
                b += rate * error
        # Считаем ошибки фиксированной модели на всём обучающем наборе.
        errors = np.count_nonzero(predict(x, w, b) != y)
        history.append(int(errors))
        if errors < best_errors:
            best_errors = errors
            best = (w.copy(), b, epoch)
        if errors == 0:
            break
    return best[0], best[1], best[2], history


# 10.4. Обучение и анализ полученных параметров.
weights, bias, epoch, history = fit_perceptron(train, target)
print("\n10. Число выполненных эпох:", len(history))
print("Ошибки после первых десяти эпох:", history[:10])
print("Лучшая эпоха на обучении:", epoch)
print("Число ошибок на ней:", history[epoch - 1])
print("Веса X1–X6:", weights.round(5))
print(f"Смещение: {bias:.5f}")

# 10.5. Оценка качества выбранной модели.
pred = predict(test, weights, bias)
train_pred = predict(train, weights, bias)
print(f"Точность на обучении: {accuracy_score(target, train_pred):.2%}")
print(f"Точность на тесте: {accuracy_score(y_test, pred):.2%}")
print("Матрица ошибок (строки — факт, столбцы — прогноз):")
print(confusion_matrix(y_test, pred, labels=[0, 1]))

# 10.6. Покажем, как менялось число ошибок при обучении.
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(range(1, len(history) + 1), history, color="#2267a3")
ax.scatter(epoch, history[epoch - 1], color="#c34426", zorder=3,
           label=f"Выбрана эпоха {epoch}")
ax.set(xlabel="Эпоха", ylabel="Количество ошибок",
       title="Ошибки персептрона на обучающей выборке")
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(here / "lab11_p10_training.png", dpi=160)

# 10.7. Дополнительный опыт: один нейрон с сигмоидой и квадратичной потерей.
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit_sigmoid(x, y, steps=2000, rate=0.1):
    w = np.random.default_rng(9).uniform(-1, 1, x.shape[1])
    b = 0.0
    for _ in range(steps):
        output = sigmoid(x @ w + b)
        delta = (y - output) * output * (1 - output)
        w += rate * (x.T @ delta) / len(y)
        b += rate * delta.mean()
    return w, b


sw, sb = fit_sigmoid(train, target)
soft = sigmoid(test @ sw + sb)
alternative = (soft >= 0.5).astype(int)
print("\n10.7. Сигмоидальный нейрон:")
print(f"Точность на тесте: {accuracy_score(y_test, alternative):.2%}")
print("Верных решений:", int((alternative == y_test).sum()), "из", len(y_test))

# 11. Сравнение двух прогнозов с фактом. Покажем и ошибку, если она есть.
correct = pred == y_test.to_numpy()
if correct.any() and not correct.all():
    pos = [np.flatnonzero(correct)[0], np.flatnonzero(~correct)[0]]
else:
    pos = [0, 1]
sample = X_test.iloc[pos]
table = holdout.loc[sample.index, ["No", price]].rename(columns={price: "Цена"})
table["Факт"] = y_test.iloc[pos]
table["Прогноз"] = pred[pos]
table["Сумма"] = test[pos] @ weights + bias
table["Сигмоида"] = soft[pos]
print("\n11. Характеристики двух сделок:")
print(sample.rename(columns=labels).to_string(index=False))
print("Вклады стандартизованных признаков до добавления смещения:")
print(pd.DataFrame(test[pos] * weights, columns=list(labels.values())[:6])
      .round(5).to_string(index=False))
print(table.round(5).to_string(index=False))

# 12. Полный код с комментариями приведён в приложении 1.
# 13–14. К отчёту прилагаются программа и исходная таблица Excel.
if plt.get_backend().lower() != "agg":
    plt.show()

