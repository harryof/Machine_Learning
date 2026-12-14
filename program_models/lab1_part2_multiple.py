# -*- coding: utf-8 -*-
"""
Лабораторная работа №1, часть 2
Построение и применение множественной логистической регрессионной модели.

Данные: Real Estate Valuation Data Set (UCI), 414 объектов недвижимости,
район Синьдянь, Новый Тайбэй (Тайвань), август 2012 - июль 2013.
https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set

Пункты задания 4-13.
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
from sklearn.preprocessing import StandardScaler          # масштабирование признаков
from sklearn.pipeline import make_pipeline                # цепочка "масштабирование -> модель"
from sklearn.linear_model import LogisticRegression       # сама модель
from sklearn.metrics import (
    mean_absolute_error,      # средняя абсолютная ошибка (MAE)
    mean_squared_error,       # средняя квадратичная ошибка (MSE)
    accuracy_score,           # доля верных ответов
    confusion_matrix,         # матрица ошибок
    classification_report,    # сводка precision / recall / f1
    roc_auc_score,            # площадь под ROC-кривой
)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)

HERE = Path(__file__).resolve().parent      # папка, где лежит этот скрипт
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
print(f"Файл: {data_path.name}")
print(f"Размер таблицы: {df.shape[0]} строк, {df.shape[1]} столбцов\n")
print("Первые 10 наблюдений:")
print(df.head(10).to_string())
print("\nОписательная статистика:")
print(df.describe().to_string())
print(f"\nПропущенных значений: {df.isna().sum().sum()}")


# ============================================================
# П.6. ВЫБОР ПЕРЕМЕННОЙ ОТКЛИКА И ФАКТОРОВ
# ============================================================
# Переменная отклика (Y) должна быть БИНАРНОЙ. Цена в данных непрерывна,
# поэтому переводим её в два класса по медиане: дороже медианы - класс 1.
PRICE = "Y house price of unit area"

# Факторы - все шесть признаков. Столбец No не берём: это номер строки,
# он не несёт информации об объекте.
FACTORS = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude",
]
FACTORS_RU = {
    "X1 transaction date": "дата сделки",
    "X2 house age": "возраст дома, лет",
    "X3 distance to the nearest MRT station": "расстояние до метро, м",
    "X4 number of convenience stores": "число магазинов рядом",
    "X5 latitude": "широта, градусы",
    "X6 longitude": "долгота, градусы",
}

threshold = df[PRICE].median()             # порог разбиения = медиана цены
Y = (df[PRICE] > threshold).astype(int)    # переменная отклика: 0 / 1
X = df[FACTORS]                            # факторы: таблица из 6 столбцов

print("\n" + "=" * 70)
print("П.6. ПЕРЕМЕННАЯ ОТКЛИКА И ФАКТОРЫ")
print("=" * 70)
print(f"Факторы (X, независимые переменные), всего {len(FACTORS)}:")
for f in FACTORS:
    print(f"   {f:42s} - {FACTORS_RU[f]}")
print("\nОтклик (Y, зависимая переменная): бинарный класс по цене")
print(f"   порог = медиана цены = {threshold}")
print(f"   класс 0 = дешёвое жильё (цена <= {threshold})")
print(f"   класс 1 = дорогое жильё (цена >  {threshold})")
print(f"\nБаланс классов: {Y.value_counts().sort_index().to_dict()}")


# ============================================================
# П.7. ТРЁХМЕРНАЯ ДИАГРАММА РАССЕИВАНИЯ
# ============================================================
# По заданию 3D-диаграмма строится, если факторов не более двух: два фактора
# по осям X и Y, отклик - по оси Z. У нас факторов шесть, поэтому для
# иллюстрации берём два фактора, сильнее всего связанных с откликом
# (с наибольшей по модулю корреляцией).
corr = X.corrwith(Y).sort_values(key=abs, ascending=False)
pair = FACTORS if len(FACTORS) <= 2 else corr.index[:2].tolist()
f1, f2 = pair

print("\n" + "=" * 70)
print("П.7. ТРЁХМЕРНАЯ ДИАГРАММА РАССЕИВАНИЯ")
print("=" * 70)
print("Корреляция факторов с откликом (по убыванию силы связи):")
for name, value in corr.items():
    print(f"   {name:42s} {value:+.3f}")
print(f"\nДля диаграммы выбраны: {f1} и {f2}")

# небольшой разброс по оси Z, чтобы точки одного класса не слились в плоскость
rng = np.random.default_rng(0)
jitter = rng.uniform(-0.04, 0.04, size=len(Y))

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(projection="3d")
for cls, color, label in [(0, "tab:blue", "класс 0 - дешёвое"),
                          (1, "tab:red", "класс 1 - дорогое")]:
    mask = Y == cls
    ax.scatter(X.loc[mask, f1], X.loc[mask, f2], Y[mask] + jitter[mask],
               c=color, s=22, alpha=0.65, label=label)
ax.set_xlabel(FACTORS_RU[f1])
ax.set_ylabel(FACTORS_RU[f2])
ax.set_zlabel("класс (0 / 1)")
ax.set_zticks([0, 1])
ax.set_title("П.7. Облако точек: два главных фактора и класс жилья")
ax.view_init(elev=22, azim=-58)
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "lab1_part2_p7_scatter3d.png", dpi=120)
print("[П.7] График сохранён: lab1_part2_p7_scatter3d.png")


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
# Факторы измеряются в очень разных единицах: дата ~2013, долгота ~121,
# расстояние - до 6500 м. Без масштабирования признаки с большими значениями
# подменяют собой свободный член, и коэффициенты теряют смысл. Поэтому перед
# моделью ставим StandardScaler: он приводит каждый признак к среднему 0 и
# стандартному отклонению 1. Pipeline запоминает среднее и разброс по
# обучающей выборке и сам применяет их к любым новым данным.
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_train, Y_train)

scaler = model.named_steps["standardscaler"]
logreg = model.named_steps["logisticregression"]

print("\n" + "=" * 70)
print("П.9. ОБУЧЕНИЕ МОДЕЛИ")
print("=" * 70)
print("Модель обучена:", model)
print(f"Классы модели: {logreg.classes_}")
print(f"Итераций до сходимости: {logreg.n_iter_[0]}")


# ============================================================
# П.10. РАБОТА МОДЕЛИ НА ОТДЕЛЬНЫХ НАБЛЮДЕНИЯХ ТЕСТОВОЙ ВЫБОРКИ
# ============================================================
n_show = 8
X_sample = X_test.head(n_show)
Y_sample = Y_test.head(n_show)

pred = model.predict(X_sample)               # предсказанный класс
proba = model.predict_proba(X_sample)[:, 1]  # вероятность класса 1

print("\n" + "=" * 70)
print("П.10. ПРОВЕРКА МОДЕЛИ НА ОТДЕЛЬНЫХ НАБЛЮДЕНИЯХ")
print("=" * 70)
print("Выбранные наблюдения тестовой выборки:")
print(X_sample.to_string())

result = pd.DataFrame({
    "цена": df.loc[X_sample.index, PRICE].values,
    "истинный класс": Y_sample.values,
    "прогноз модели": pred,
    "вероятность класса 1": proba.round(4),
    "верно?": np.where(pred == Y_sample.values, "да", "НЕТ"),
}, index=X_sample.index)
print("\nРезультаты работы модели:")
print(result.to_string())
print(f"\nВЫВОД: из {n_show} наблюдений верно классифицировано "
      f"{(pred == Y_sample.values).sum()}.")


# ============================================================
# П.11. КОЭФФИЦИЕНТЫ ЛОГИСТИЧЕСКОЙ РЕГРЕССИОННОЙ МОДЕЛИ
# ============================================================
# Модель обучена на масштабированных признаках, поэтому её коэффициенты
# показывают изменение z при росте признака на одно стандартное отклонение.
# Их удобно сравнивать между собой: чем больше по модулю, тем сильнее влияние.
b_std = logreg.coef_[0]
b0_std = logreg.intercept_[0]

# Пересчёт в исходные единицы измерения (метры, годы, градусы):
#   b_j = b_std_j / s_j,   b0 = b0_std - сумма(b_std_j * m_j / s_j),
# где m_j и s_j - среднее и стандартное отклонение признака по обучающей выборке.
b_raw = b_std / scaler.scale_
b0_raw = b0_std - np.sum(b_std * scaler.mean_ / scaler.scale_)

coefs = pd.DataFrame({
    "фактор": [FACTORS_RU[f] for f in FACTORS],
    "коэф. (станд.)": b_std.round(4),
    "коэф. (исх. единицы)": b_raw,
    "влияние на p(дорогое)": np.where(b_std > 0, "повышает", "понижает"),
}).sort_values("коэф. (станд.)", key=abs, ascending=False)

print("\n" + "=" * 70)
print("П.11. КОЭФФИЦИЕНТЫ МОДЕЛИ")
print("=" * 70)
print(f"Свободный член (станд. признаки):  b0 = {b0_std:.6f}")
print(f"Свободный член (исходные единицы): b0 = {b0_raw:.6f}\n")
print(coefs.to_string(index=False, float_format=lambda v: f"{v:.8f}"))

print("\nУравнение модели в исходных единицах:")
terms = " ".join(f"{'+' if b >= 0 else '-'} {abs(b):.6f}*X{i + 1}" for i, b in enumerate(b_raw))
print(f"   z = {b0_raw:.6f} {terms}")
print("   p = 1 / (1 + e^(-z))")

# Проверка: уравнение в исходных единицах даёт те же вероятности, что и модель
z_check = b0_raw + X_test.to_numpy() @ b_raw
p_check = 1 / (1 + np.exp(-z_check))
same = np.allclose(p_check, model.predict_proba(X_test)[:, 1])
print(f"\nПроверка уравнения на тестовой выборке: {'совпадает с моделью' if same else 'НЕ совпадает'}")


# ============================================================
# П.12. ПРОГНОЗ ДЛЯ НОВЫХ ОБЪЕКТОВ
# ============================================================
# Новые объекты задаём по всем шести факторам, в пределах диапазонов данных.
new_objects = pd.DataFrame(
    [
        [2013.500,  3.0,  150, 8, 24.980, 121.540],
        [2013.500, 38.0,  250, 7, 24.978, 121.541],
        [2013.250, 16.0,  900, 4, 24.970, 121.532],
        [2013.250, 10.0, 3500, 1, 24.950, 121.495],
        [2012.917, 30.0, 5000, 0, 24.945, 121.480],
    ],
    columns=FACTORS,
)
descriptions = [
    "новый дом у метро",
    "старый дом у метро",
    "средний вариант",
    "новый дом далеко от метро",
    "старый дом на окраине",
]

new_pred = model.predict(new_objects)
new_proba = model.predict_proba(new_objects)[:, 1]

print("\n" + "=" * 70)
print("П.12. ПРОГНОЗ ДЛЯ НОВЫХ ОБЪЕКТОВ")
print("=" * 70)
print(new_objects.assign(описание=descriptions).to_string())

forecast = pd.DataFrame({
    "описание": descriptions,
    "вероятность класса 1": new_proba.round(4),
    "прогноз класса": new_pred,
    "интерпретация": ["дорогое" if c == 1 else "дешёвое" for c in new_pred],
})
print("\nРезультат прогноза:")
print(forecast.to_string())


# ============================================================
# П.13. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ
# ============================================================
Y_pred = model.predict(X_test)
Y_proba = model.predict_proba(X_test)[:, 1]

mae = mean_absolute_error(Y_test, Y_pred)
mse = mean_squared_error(Y_test, Y_pred)
acc = accuracy_score(Y_test, Y_pred)
auc = roc_auc_score(Y_test, Y_proba)

print("\n" + "=" * 70)
print("П.13. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ")
print("=" * 70)
print(f"Средняя абсолютная ошибка   MAE = {mae:.4f}")
print(f"Средняя квадратичная ошибка MSE = {mse:.4f}")
print(f"Корень из MSE              RMSE = {np.sqrt(mse):.4f}")
print(f"\nКачество модели (accuracy)      = {acc:.4f}  ({acc * 100:.2f}%)")
print(f"model.score(X_test, Y_test)     = {model.score(X_test, Y_test):.4f}")
print(f"ROC-AUC                         = {auc:.4f}")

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

# Сравнение с однофакторной моделью из части 1 на том же разбиении
ONE = "X3 distance to the nearest MRT station"
one_model = LogisticRegression().fit(X_train[[ONE]], Y_train)
one_acc = one_model.score(X_test[[ONE]], Y_test)
one_auc = roc_auc_score(Y_test, one_model.predict_proba(X_test[[ONE]])[:, 1])

print("Сравнение с однофакторной моделью (часть 1, то же разбиение):")
print(pd.DataFrame(
    {"accuracy": [one_acc, acc], "ROC-AUC": [one_auc, auc]},
    index=["1 фактор (расстояние до метро)", f"{len(FACTORS)} факторов"],
).round(4).to_string())
print(f"\nДоля дорогого жилья в тестовой выборке: {Y_test.mean():.4f} "
      f"(столько даст ответ 'всегда дорогое')")

print("\nВЫВОД:")
print("Для бинарных меток 0/1 MAE и MSE совпадают и равны доле ошибок,")
print(f"поэтому accuracy = 1 - MAE = {1 - mae:.4f}.")

# Показываем графики в окнах, если matplotlib нашёл графический бэкенд.
# Если бэкенд неинтерактивный (например, agg), просто сообщаем, где файл.
if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "template"):
    print(f"\nГрафик не может быть показан в окне: бэкенд "
          f"'{matplotlib.get_backend()}' неинтерактивный.")
    print(f"Изображение сохранено в папке: {HERE}")
else:
    plt.show()
