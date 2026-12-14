# -*- coding: utf-8 -*-
"""
Лабораторная работа №1
Однофакторная бинарная классификация методом логистической регрессии.

Данные: Real Estate Valuation Data Set (UCI), 414 объектов недвижимости,
район Синьдянь, Новый Тайбэй (Тайвань), август 2012 - июль 2013.

Пункты задания 4-14.
"""

# ============================================================
# П.4. ИМПОРТ НЕОБХОДИМЫХ ПАКЕТОВ И КЛАССОВ
# ============================================================
from pathlib import Path                            # работа с путями к файлам

import numpy as np                                  # численные массивы
import pandas as pd                                 # таблицы данных
import matplotlib                                   # настройки графической подсистемы
import matplotlib.pyplot as plt                     # построение графиков

from sklearn.model_selection import train_test_split      # разбиение выборки
from sklearn.linear_model import LogisticRegression       # сама модель
from sklearn.metrics import (
    mean_absolute_error,      # средняя абсолютная ошибка (MAE)
    mean_squared_error,       # средняя квадратичная ошибка (MSE)
    accuracy_score,           # доля верных ответов
    confusion_matrix,         # матрица ошибок
    classification_report,    # сводка precision / recall / f1
    roc_auc_score,            # площадь под ROC-кривой
)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# Папка, где лежит этот скрипт. Графики сохраняем сюда же, а не в текущую
# папку запуска, иначе при запуске из другого каталога файлы разбредутся.
HERE = Path(__file__).resolve().parent
DATA_NAME = "Real estate valuation data set.xlsx"


# ============================================================
# П.5. ЗАГРУЗКА ДАННЫХ И ИХ ВЫВОД НА ПЕЧАТЬ
# ============================================================
# Файл данных ищем сначала рядом со скриптом (так будет при сдаче работы:
# py-файл и файл данных в одной папке), затем в папке datasets проекта.
candidates = [HERE / DATA_NAME, HERE.parent / "datasets" / DATA_NAME]
data_path = next((p for p in candidates if p.exists()), None)
if data_path is None:
    raise FileNotFoundError(
        "Не найден файл данных. Положите его рядом со скриптом:\n  " + str(candidates[0])
    )

df = pd.read_excel(data_path)

print("=" * 70)
print("П.5. ИСХОДНЫЕ ДАННЫЕ")
print("=" * 70)
print(f"Размер таблицы: {df.shape[0]} строк, {df.shape[1]} столбцов\n")
print("Первые 10 наблюдений:")
print(df.head(10).to_string())
print("\nОписательная статистика:")
print(df.describe().to_string())
print(f"\nПропущенных значений: {df.isna().sum().sum()}")


# ============================================================
# П.6. ВЫБОР ПЕРЕМЕННОЙ ОТКЛИКА И ФАКТОРА
# ============================================================
# Переменная отклика (зависимая, Y) должна быть БИНАРНОЙ.
# В исходных данных цена непрерывна, поэтому переводим её в два класса
# по медиане: дороже медианы - класс 1, иначе - класс 0.
PRICE = "Y house price of unit area"
FACTOR = "X3 distance to the nearest MRT station"

threshold = df[PRICE].median()            # порог разбиения = медиана цены
Y = (df[PRICE] > threshold).astype(int)   # переменная отклика: 0 / 1
X = df[[FACTOR]]                          # фактор: ОДИН признак (двумерный!)

print("\n" + "=" * 70)
print("П.6. ПЕРЕМЕННАЯ ОТКЛИКА И ФАКТОР")
print("=" * 70)
print(f"Фактор (X, независимая переменная): {FACTOR}")
print("   расстояние до ближайшей станции метро, метры")
print("Отклик (Y, зависимая переменная): бинарный класс по цене")
print(f"   порог = медиана цены = {threshold}")
print(f"   класс 0 = дешёвое жильё (цена <= {threshold})")
print(f"   класс 1 = дорогое жильё (цена >  {threshold})")
print(f"\nБаланс классов: {Y.value_counts().sort_index().to_dict()}")
print("Классы сбалансированы, перекоса нет.")


# ============================================================
# П.7. ДИАГРАММА РАССЕИВАНИЯ (ОБЛАКО ТОЧЕК)
# ============================================================
# Добавляем небольшой вертикальный разброс (jitter), иначе все точки
# сольются в две горизонтальные линии на уровнях 0 и 1.
rng = np.random.default_rng(0)
jitter = rng.uniform(-0.03, 0.03, size=len(Y))

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(X[FACTOR][Y == 0], Y[Y == 0] + jitter[Y == 0],
           c="tab:blue", alpha=0.6, s=25, label="класс 0 - дешёвое")
ax.scatter(X[FACTOR][Y == 1], Y[Y == 1] + jitter[Y == 1],
           c="tab:red", alpha=0.6, s=25, label="класс 1 - дорогое")
ax.set_xlabel("Расстояние до ближайшего метро, м")
ax.set_ylabel("Класс (0 / 1)")
ax.set_title("П.7. Диаграмма рассеивания: расстояние до метро и класс жилья")
ax.set_yticks([0, 1])
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "lab1_p7_scatter.png", dpi=120)
print("\n[П.7] График сохранён: lab1_p7_scatter.png")


# ============================================================
# П.8. ФОРМИРОВАНИЕ ОБУЧАЮЩЕЙ И ТЕСТОВОЙ ВЫБОРОК
# ============================================================
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.25, random_state=9
)

print("\n" + "=" * 70)
print("П.8. РАЗБИЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ")
print("=" * 70)
print(f"Обучающая выборка: X_train {X_train.shape}, Y_train {Y_train.shape}")
print(f"Тестовая выборка:  X_test  {X_test.shape},  Y_test  {Y_test.shape}")
print(f"Доля тестовой выборки: {len(X_test) / len(X) * 100:.0f}%")


# ============================================================
# П.9. ПОСТРОЕНИЕ НАТРЕНИРОВАННОЙ МОДЕЛИ LogisticRegression
# ============================================================
model = LogisticRegression()
model.fit(X_train, Y_train)      # обучение на обучающей выборке

print("\n" + "=" * 70)
print("П.9. ОБУЧЕНИЕ МОДЕЛИ")
print("=" * 70)
print("Модель обучена:", model)
print(f"Классы модели: {model.classes_}")


# ============================================================
# П.10. РАБОТА МОДЕЛИ НА ОТДЕЛЬНЫХ НАБЛЮДЕНИЯХ ТЕСТОВОЙ ВЫБОРКИ
# ============================================================
n_show = 8
X_sample = X_test.head(n_show)
Y_sample = Y_test.head(n_show)

pred = model.predict(X_sample)               # предсказанный класс
proba = model.predict_proba(X_sample)[:, 1]  # вероятность класса 1

result = pd.DataFrame({
    "расстояние, м": X_sample[FACTOR].values.round(2),
    "истинный класс": Y_sample.values,
    "прогноз модели": pred,
    "вероятность класса 1": proba.round(4),
    "верно?": np.where(pred == Y_sample.values, "да", "НЕТ"),
}, index=X_sample.index)

print("\n" + "=" * 70)
print("П.10. ПРОВЕРКА МОДЕЛИ НА ОТДЕЛЬНЫХ НАБЛЮДЕНИЯХ")
print("=" * 70)
print(result.to_string())
print(f"\nВЫВОД: из {n_show} наблюдений верно классифицировано "
      f"{(pred == Y_sample.values).sum()}.")
print("Чем ближе метро, тем выше вероятность класса 1 (дорогое жильё).")
print("Ошибки возникают у объектов, лежащих близко к границе разделения.")


# ============================================================
# П.11. КОЭФФИЦИЕНТЫ ЛОГИСТИЧЕСКОЙ РЕГРЕССИОННОЙ МОДЕЛИ
# ============================================================
b0 = model.intercept_[0]     # свободный член
b1 = model.coef_[0][0]       # коэффициент при факторе

print("\n" + "=" * 70)
print("П.11. КОЭФФИЦИЕНТЫ МОДЕЛИ")
print("=" * 70)
print(f"Свободный член (intercept)  b0 = {b0:.6f}")
print(f"Коэффициент при факторе     b1 = {b1:.8f}")
print("\nУравнение модели:")
print(f"   z = {b0:.6f} + ({b1:.8f}) * X")
print("   p = 1 / (1 + e^(-z))")
print("\nb1 отрицательный: с ростом расстояния до метро вероятность")
print("попасть в класс 'дорогое жильё' убывает.")
print(f"Изменение шанса при удалении на 100 м: в {np.exp(b1 * 100):.4f} раза.")

# Точка, где p = 0.5 (граница принятия решения): z = 0  =>  X = -b0/b1
x_boundary = -b0 / b1
print(f"Граница решения (p = 0.5): X = {x_boundary:.1f} м")


# ============================================================
# П.12. ЛОГИСТИЧЕСКАЯ КРИВАЯ НА ДИАГРАММЕ РАССЕИВАНИЯ
# ============================================================
x_grid = np.linspace(X[FACTOR].min(), X[FACTOR].max(), 500).reshape(-1, 1)
x_grid_df = pd.DataFrame(x_grid, columns=[FACTOR])
p_grid = model.predict_proba(x_grid_df)[:, 1]

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(X[FACTOR][Y == 0], Y[Y == 0] + jitter[Y == 0],
           c="tab:blue", alpha=0.4, s=22, label="класс 0 - дешёвое")
ax.scatter(X[FACTOR][Y == 1], Y[Y == 1] + jitter[Y == 1],
           c="tab:red", alpha=0.4, s=22, label="класс 1 - дорогое")
ax.plot(x_grid, p_grid, c="black", lw=2.5, label="логистическая кривая p(X)")
ax.axhline(0.5, color="gray", ls="--", lw=1, label="порог 0.5")
ax.axvline(x_boundary, color="green", ls=":", lw=2,
           label=f"граница решения X={x_boundary:.0f} м")
ax.set_xlabel("Расстояние до ближайшего метро, м")
ax.set_ylabel("Вероятность класса 1")
ax.set_title("П.12. Логистическая кривая на облаке точек")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "lab1_p12_curve.png", dpi=120)
print("\n[П.12] График сохранён: lab1_p12_curve.png")


# ============================================================
# П.13. ПРОГНОЗ ДЛЯ НОВЫХ ОБЪЕКТОВ
# ============================================================
new_dist = np.array([100, 600, 1100, 1800, 3000, 5000]).reshape(-1, 1)
new_df = pd.DataFrame(new_dist, columns=[FACTOR])

new_pred = model.predict(new_df)
new_proba = model.predict_proba(new_df)[:, 1]

forecast = pd.DataFrame({
    "расстояние, м": new_dist.ravel(),
    "вероятность класса 1": new_proba.round(4),
    "прогноз класса": new_pred,
    "интерпретация": ["дорогое" if c == 1 else "дешёвое" for c in new_pred],
})

print("\n" + "=" * 70)
print("П.13. ПРОГНОЗ ДЛЯ НОВЫХ ОБЪЕКТОВ")
print("=" * 70)
print(forecast.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(x_grid, p_grid, c="black", lw=2, label="логистическая кривая")
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.scatter(new_dist.ravel(), new_proba, s=200, marker="*",
           c=["tab:red" if c == 1 else "tab:blue" for c in new_pred],
           edgecolors="black", zorder=5, label="новые объекты")
for i, (d, p, c) in enumerate(zip(new_dist.ravel(), new_proba, new_pred)):
    # подписи чередуем: чётные - сверху справа, нечётные - снизу справа,
    # иначе соседние точки перекрывают друг друга
    offset = (14, 14) if i % 2 == 0 else (14, -40)
    ax.annotate(f"{d} м\np={p:.2f}\nкласс {c}",
                (d, p), textcoords="offset points", xytext=offset, fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.85))
ax.set_ylim(-0.1, 1.05)
ax.set_xlabel("Расстояние до ближайшего метро, м")
ax.set_ylabel("Вероятность класса 1")
ax.set_title("П.13. Результаты прогнозирования для новых объектов")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "lab1_p13_forecast.png", dpi=120)
print("\n[П.13] График сохранён: lab1_p13_forecast.png")


# ============================================================
# П.14. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ
# ============================================================
Y_pred = model.predict(X_test)
Y_proba = model.predict_proba(X_test)[:, 1]

mae = mean_absolute_error(Y_test, Y_pred)
mse = mean_squared_error(Y_test, Y_pred)
acc = accuracy_score(Y_test, Y_pred)

print("\n" + "=" * 70)
print("П.14. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ")
print("=" * 70)
print(f"Средняя абсолютная ошибка   MAE = {mae:.4f}")
print(f"Средняя квадратичная ошибка MSE = {mse:.4f}")
print(f"Корень из MSE              RMSE = {np.sqrt(mse):.4f}")
print(f"\nКачество модели (accuracy)      = {acc:.4f}  ({acc * 100:.2f}%)")
print(f"model.score(X_test, Y_test)     = {model.score(X_test, Y_test):.4f}")
print(f"ROC-AUC                         = {roc_auc_score(Y_test, Y_proba):.4f}")

print("\nМатрица ошибок:")
cm = confusion_matrix(Y_test, Y_pred)
print(pd.DataFrame(cm,
                   index=["истина: 0", "истина: 1"],
                   columns=["прогноз: 0", "прогноз: 1"]).to_string())
tn, fp, fn, tp = cm.ravel()
print(f"\n  TN = {tn}  верно распознано дешёвое жильё")
print(f"  FP = {fp}  дешёвое ошибочно названо дорогим")
print(f"  FN = {fn}  дорогое ошибочно названо дешёвым")
print(f"  TP = {tp}  верно распознано дорогое жильё")

print("\nПодробный отчёт:")
print(classification_report(Y_test, Y_pred,
                            target_names=["дешёвое (0)", "дорогое (1)"]))

print("ВЫВОД:")
print("Для бинарных меток 0/1 MAE и MSE совпадают и равны доле ошибок,")
print(f"поскольку |0-1| = (0-1)^2 = 1. Отсюда accuracy = 1 - MAE = {1 - mae:.4f}.")
print(f"Модель по ОДНОМУ фактору даёт {acc * 100:.1f}% верных ответов")
print("против 50% при случайном угадывании, то есть расстояние до метро")
print("само по себе объясняет значительную часть различий в цене жилья.")

# Показываем графики в окнах, если matplotlib нашёл графический бэкенд.
# Если бэкенд неинтерактивный (например, agg - когда в Python нет tkinter),
# окна открыть нельзя, поэтому просто сообщаем, где лежат сохранённые файлы.
if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "template"):
    print(f"\nГрафики не могут быть показаны в окнах: бэкенд "
          f"'{matplotlib.get_backend()}' неинтерактивный.")
    print(f"Готовые изображения сохранены в папке: {HERE}")
else:
    plt.show()
