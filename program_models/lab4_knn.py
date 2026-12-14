# -*- coding: utf-8 -*-
"""
Лабораторная работа №4
Решение задачи классификации методом k ближайших соседей (K-Nearest Neighbors).

Данные: Real Estate Valuation Data Set (UCI), 414 объектов недвижимости,
район Синьдянь, Новый Тайбэй (Тайвань), август 2012 - июль 2013.
https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set

Нумерация участков кода соответствует нумерации задач задания.
"""

# ============================================================
# 4. ИМПОРТ НЕОБХОДИМЫХ ПАКЕТОВ И КЛАССОВ
# ============================================================
from pathlib import Path                            # работа с путями к файлам

import numpy as np                                  # численные массивы
import pandas as pd                                 # таблицы данных
import matplotlib                                   # настройки графической подсистемы
import matplotlib.pyplot as plt                     # построение графиков

from sklearn.model_selection import (
    train_test_split,            # разбиение на обучающую и тестовую выборки
    cross_val_score,             # кросс-валидация для подбора числа соседей k
    RepeatedStratifiedKFold,     # повторная кросс-валидация с учётом классов
)
from sklearn.preprocessing import StandardScaler          # масштабирование признаков
from sklearn.pipeline import make_pipeline                # цепочка "масштабирование -> модель"
from sklearn.neighbors import KNeighborsClassifier        # метод k ближайших соседей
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
# 5. ОПИСАНИЕ НАБОРА ДАННЫХ, ЗАГРУЗКА И ПЕЧАТЬ ПЕРВЫХ 10 НАБЛЮДЕНИЙ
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

PRICE = "Y house price of unit area"
FACTORS = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude",
]
# Короткие русские названия - для подписей в таблицах и на графиках
FACTORS_RU = {
    "X1 transaction date": "дата сделки",
    "X2 house age": "возраст дома, лет",
    "X3 distance to the nearest MRT station": "расстояние до метро, м",
    "X4 number of convenience stores": "число магазинов рядом",
    "X5 latitude": "широта, градусы",
    "X6 longitude": "долгота, градусы",
}

print("=" * 70)
print("ЗАДАЧА 5. ОПИСАНИЕ И ЗАГРУЗКА ДАННЫХ")
print("=" * 70)
print("Набор данных: Real Estate Valuation Data Set (UCI, id 477)")
print("414 сделок с жильём, район Синьдянь, Новый Тайбэй (Тайвань),")
print("период с августа 2012 по июль 2013 года.\n")
print("Поля данных:")
print("   No                                         - порядковый номер записи")
for f in FACTORS:
    print(f"   {f:42s} - {FACTORS_RU[f]}")
print(f"   {PRICE:42s} - цена единицы площади")
print("                                                (10 000 тайв. долл. за пин, 1 пин = 3,3 кв.м)")
print(f"\nРазмер таблицы: {df.shape[0]} строк, {df.shape[1]} столбцов")
print("\nПервые 10 наблюдений:")
print(df.head(10).to_string())


# ============================================================
# 6. ПОДГОТОВКА ДАННЫХ: ПРОПУСКИ И ВЫБРОСЫ
# ============================================================
print("\n" + "=" * 70)
print("ЗАДАЧА 6. ПОДГОТОВКА ДАННЫХ")
print("=" * 70)

# 6.1 Пропущенные значения
print("Пропущенные значения по столбцам:")
print(df.isna().sum().to_string())
print(f"Всего пропусков: {df.isna().sum().sum()}")
print(f"Полных дубликатов строк: {df.duplicated().sum()}")
print("Пропусков и дубликатов нет, заполнять или удалять наблюдения не требуется.")

# 6.2 Выбросы. Правило межквартильного размаха (IQR): выбросом считается
# значение за пределами [Q1 - 1.5*IQR; Q3 + 1.5*IQR], где Q1 и Q3 -
# первый и третий квартили, IQR = Q3 - Q1.
# Для метода k ближайших соседей удаление выбросов особенно важно: далёкий
# объект искажает расстояния и может попасть в соседи к обычным объектам.
print("\nПоиск выбросов методом межквартильного размаха (IQR):")
keep = pd.Series(True, index=df.index)       # маска строк, которые оставляем
for column in FACTORS + [PRICE]:
    q1, q3 = df[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    is_outlier = (df[column] < low) | (df[column] > high)
    keep &= ~is_outlier                      # строку с выбросом исключаем
    print(f"   {column:42s} границы [{low:9.3f}; {high:9.3f}]  выбросов: {is_outlier.sum():3d}")

data = df[keep].reset_index(drop=True)       # очищенный набор данных
print(f"\nУдалено строк с выбросами: {len(df) - len(data)} из {len(df)}")
print(f"Осталось наблюдений: {len(data)}")


# ============================================================
# 7. МАТРИЦА КОРРЕЛЯЦИИ, ВЫБОР ПЕРЕМЕННОЙ ОТКЛИКА И ФАКТОРОВ
# ============================================================
print("\n" + "=" * 70)
print("ЗАДАЧА 7. МАТРИЦА КОРРЕЛЯЦИИ, ОТКЛИК И ФАКТОРЫ")
print("=" * 70)
print("Матрица корреляции (коэффициенты Пирсона):")
print(data[FACTORS + [PRICE]].corr().round(3).to_string())

# Метод k ближайших соседей решает задачу классификации, поэтому переменная
# отклика должна быть категориальной. Цена непрерывна, переводим её в два
# класса по медиане: дороже медианы - класс 1 (дорогое жильё).
threshold = data[PRICE].median()
Y = (data[PRICE] > threshold).astype(int)
X = data[FACTORS]

print("\nПеременная отклика (Y): класс жилья по цене.")
print(f"   порог = медиана цены после очистки = {threshold}")
print(f"   класс 0 = дешёвое жильё (цена <= {threshold})")
print(f"   класс 1 = дорогое жильё (цена >  {threshold})")
print(f"   баланс классов: {Y.value_counts().sort_index().to_dict()}")
print("\nФакторы (X): все шесть признаков X1-X6.")
print("Обоснование выбора:")
print("   - столбец No исключён: это порядковый номер записи, информации об объекте не несёт;")
print("   - столбец с ценой исключён из факторов: из него получена переменная отклика,")
print("     иначе модель предсказывала бы класс по самой цене;")
print("   - по матрице корреляции сильнее всего с ценой связаны расстояние до метро")
print(f"     ({data[PRICE].corr(data[FACTORS[2]]):+.3f}) и число магазинов рядом")
print(f"     ({data[PRICE].corr(data[FACTORS[3]]):+.3f}), слабее всего - дата сделки")
print(f"     ({data[PRICE].corr(data[FACTORS[0]]):+.3f});")
print("   - метод k ближайших соседей использует все признаки одновременно через")
print("     расстояние между объектами, поэтому оставляем все шесть.")


# ============================================================
# 8. ФОРМИРОВАНИЕ ОБУЧАЮЩЕЙ И ТЕСТОВОЙ ВЫБОРОК
# ============================================================
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=9
)

print("\n" + "=" * 70)
print("ЗАДАЧА 8. ОБУЧАЮЩАЯ И ТЕСТОВАЯ ВЫБОРКИ")
print("=" * 70)
print(f"Обучающая выборка: X_train {X_train.shape}, Y_train {Y_train.shape}")
print(f"Тестовая выборка:  X_test  {X_test.shape},  Y_test  {Y_test.shape}")
print(f"Доля тестовой выборки: {len(X_test) / len(X) * 100:.0f}%")


# ============================================================
# 9. ВИЗУАЛИЗАЦИЯ ДАННЫХ (ЕСЛИ ЧИСЛО ФАКТОРОВ m <= 2)
# ============================================================
print("\n" + "=" * 70)
print("ЗАДАЧА 9. ВИЗУАЛИЗАЦИЯ ДАННЫХ")
print("=" * 70)
print(f"Число факторов m = {len(FACTORS)} > 2, поэтому облако точек по всем")
print("факторам построить нельзя: потребовалось бы семимерное пространство.")
print("Для иллюстрации строим облако точек по двум факторам, сильнее всего")
print("связанным с откликом по модулю коэффициента корреляции.")

corr_with_y = X.corrwith(Y).sort_values(key=abs, ascending=False)
f1, f2 = (FACTORS if len(FACTORS) <= 2 else corr_with_y.index[:2].tolist())
print(f"Выбраны факторы: {f1} и {f2}")

fig, ax = plt.subplots(figsize=(10, 6))
for cls, color, label in [(0, "tab:blue", "класс 0 - дешёвое"),
                          (1, "tab:red", "класс 1 - дорогое")]:
    mask = Y == cls
    ax.scatter(X.loc[mask, f1], X.loc[mask, f2],
               c=color, s=26, alpha=0.65, edgecolors="none", label=label)
ax.set_xlabel(FACTORS_RU[f1])
ax.set_ylabel(FACTORS_RU[f2])
ax.set_title("Задача 9. Облако точек по двум главным факторам")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "lab4_p9_scatter.png", dpi=120)
print("График сохранён: lab4_p9_scatter.png")


# ============================================================
# 10. ОТДЕЛЕНИЕ ПЕРЕМЕННОЙ ОТКЛИКА ОТ ДАННЫХ
# ============================================================
# Из таблицы удаляем столбец с прогнозными значениями (цену) и служебный
# столбец No. Остаётся матрица факторов X, по которой обучается модель.
X_only = data.drop(columns=["No", PRICE])

print("\n" + "=" * 70)
print("ЗАДАЧА 10. ОТДЕЛЕНИЕ ПЕРЕМЕННОЙ ОТКЛИКА")
print("=" * 70)
print(f"Столбцы исходной таблицы ({len(data.columns)}): {list(data.columns)}")
print(f"\nУдалены столбцы: ['No', '{PRICE}']")
print(f"Столбцы матрицы факторов ({len(X_only.columns)}): {list(X_only.columns)}")
print(f"Совпадает с X, использованной для обучения: {list(X_only.columns) == list(X.columns)}")
print(f"Размер матрицы факторов: {X_only.shape}, размер вектора отклика: {Y.shape}")
print("\nПервые 5 строк матрицы факторов (столбца с ценой в ней нет):")
print(X_only.head().to_string())


# ============================================================
# 11. ПОСТРОЕНИЕ НАТРЕНИРОВАННОЙ МОДЕЛИ МЕТОДОМ K БЛИЖАЙШИХ СОСЕДЕЙ
# ============================================================
# Метод k ближайших соседей не строит формулу и ничего не "обучает" в обычном
# смысле: он запоминает обучающую выборку, а для нового объекта находит k
# самых близких к нему объектов и выдаёт класс, за который "проголосовало"
# большинство соседей. Близость измеряется евклидовым расстоянием.
print("\n" + "=" * 70)
print("ЗАДАЧА 11. ПОСТРОЕНИЕ МОДЕЛИ K БЛИЖАЙШИХ СОСЕДЕЙ")
print("=" * 70)

# 11.1 Почему признаки нужно масштабировать.
# Расстояние между объектами складывается из разностей по всем признакам.
# Признак с большим разбросом вносит в расстояние несоизмеримо больший вклад,
# то есть остальные признаки почти не влияют на выбор соседей.
print("Разброс признаков в исходных единицах (стандартное отклонение):")
for name in FACTORS:
    print(f"   {FACTORS_RU[name]:24s} {X[name].std():10.4f}")

variance_share = X.var() / X.var().sum() * 100
print("\nДоля признака в квадрате евклидова расстояния БЕЗ масштабирования:")
for name in FACTORS:
    print(f"   {FACTORS_RU[name]:24s} {variance_share[name]:7.3f} %")
print("\nНа расстояние до метро приходится почти весь вклад: без масштабирования")
print("метод фактически учитывает только один признак, а остальные игнорирует.")
print("Поэтому перед моделью ставим StandardScaler - он приводит каждый признак")
print("к среднему 0 и стандартному отклонению 1, и все признаки получают равный вес.")
print("Масштабирование и модель объединены в цепочку (Pipeline): это гарантирует,")
print("что среднее и разброс считаются только по обучающей части данных.")

# 11.2 Подбор числа соседей k по кросс-валидации НА ОБУЧАЮЩЕЙ выборке.
# Тестовая выборка при подборе не используется: иначе оценка качества
# окажется завышенной. Для метода k ближайших соседей оценки кросс-валидации
# заметно колеблются, поэтому берём ПОВТОРНУЮ кросс-валидацию: 5 блоков,
# повторённых 10 раз, итого 50 оценок, и усредняем их.
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
print("\nПодбор числа соседей k по повторной кросс-валидации (5 блоков x 10 повторов):")
print(f"{'k':>3} | {'со StandardScaler':>22} | {'без масштабирования':>22}")
print("-" * 54)

k_values = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25]
scaled_scores, raw_scores, scaled_std, raw_std = {}, {}, {}, {}
for k in k_values:
    scaled = cross_val_score(
        make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
        X_train, Y_train, cv=cv)
    raw = cross_val_score(
        KNeighborsClassifier(n_neighbors=k), X_train, Y_train, cv=cv)
    scaled_scores[k], scaled_std[k] = scaled.mean(), scaled.std()
    raw_scores[k], raw_std[k] = raw.mean(), raw.std()
    print(f"{k:3d} | {scaled.mean():.4f} ± {scaled.std():.4f}      "
          f"| {raw.mean():.4f} ± {raw.std():.4f}")

best_k = max(scaled_scores, key=scaled_scores.get)
best_k_raw = max(raw_scores, key=raw_scores.get)
print(f"\nЛучшее k с масштабированием:  k = {best_k} (точность {scaled_scores[best_k]:.4f})")
print(f"Лучшее k без масштабирования: k = {best_k_raw} (точность {raw_scores[best_k_raw]:.4f})")
print(f"\nОбратите внимание: разброс оценок (± {scaled_std[best_k]:.4f}) заметно больше")
print("разницы между соседними значениями k. Это значит, что кривая точности")
print("почти плоская: любое k от 3 до 25 даёт практически одинаковый результат,")
print("и выбор конкретного значения в этих пределах не принципиален.")

# 11.3 Итоговая модель: масштабирование + k ближайших соседей.
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k))
model.fit(X_train, Y_train)
knn = model.named_steps["kneighborsclassifier"]

print("\nИтоговая модель:", model)
print(f"   число соседей k = {knn.n_neighbors}")
print(f"   метрика расстояния: {knn.metric} (евклидово расстояние)")
print(f"   объектов запомнено: {knn.n_samples_fit_}")
print(f"   точность на обучающей выборке = {model.score(X_train, Y_train):.4f}")
print(f"   точность на тестовой выборке  = {model.score(X_test, Y_test):.4f}")

# График зависимости точности от числа соседей.
# Полосы показывают разброс оценок (± одно стандартное отклонение): они
# широкие и перекрываются, поэтому различия между значениями k несущественны.
fig, ax = plt.subplots(figsize=(10, 6))
mean_scaled = np.array([scaled_scores[k] for k in k_values])
std_scaled = np.array([scaled_std[k] for k in k_values])
mean_raw = np.array([raw_scores[k] for k in k_values])
std_raw = np.array([raw_std[k] for k in k_values])

ax.fill_between(k_values, mean_scaled - std_scaled, mean_scaled + std_scaled,
                color="tab:blue", alpha=0.15)
ax.fill_between(k_values, mean_raw - std_raw, mean_raw + std_raw,
                color="tab:gray", alpha=0.15)
ax.plot(k_values, mean_scaled, "o-", color="tab:blue", lw=2,
        label="со StandardScaler")
ax.plot(k_values, mean_raw, "s--", color="tab:gray", lw=1.5,
        label="без масштабирования")
ax.axvline(best_k, color="tab:red", ls=":", lw=2, label=f"выбрано k = {best_k}")
ax.set_xlabel("число соседей k")
ax.set_ylabel("точность на кросс-валидации")
ax.set_title("Задача 11. Подбор числа соседей k")
ax.set_xticks(k_values)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "lab4_p11_k_selection.png", dpi=120)
print("\nГрафик подбора k сохранён: lab4_p11_k_selection.png")

print("\nВЫВОД:")
print("1) При k = 1 модель запоминает обучающую выборку почти наизусть")
print("   (каждый объект сам себе ближайший сосед), но на новых данных работает")
print("   хуже всего - это переобучение. С ростом k граница между классами")
print("   сглаживается, и точность на кросс-валидации сначала растёт.")
print("2) При слишком большом k в голосование попадают далёкие объекты,")
print("   и модель начинает выдавать один и тот же преобладающий класс.")
print("3) Без масштабирования точность на этих данных оказалась выше. Причина")
print("   не в преимуществе метода: расстояние до метро даёт 99.97% вклада в")
print("   расстояние, поэтому модель работает по одному самому информативному")
print("   признаку. Это случайность выбора единиц измерения: если записать")
print("   расстояние в километрах, доминировать начнёт возраст дома, и точность")
print("   упадёт. Поэтому в качестве итоговой выбрана модель с масштабированием -")
print("   её результат не зависит от того, в каких единицах записаны признаки.")


# ============================================================
# 12. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ
# ============================================================
Y_pred = model.predict(X_test)
Y_proba = model.predict_proba(X_test)[:, 1]

mae = mean_absolute_error(Y_test, Y_pred)
mse = mean_squared_error(Y_test, Y_pred)
acc = accuracy_score(Y_test, Y_pred)

print("\n" + "=" * 70)
print("ЗАДАЧА 12. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ")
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
print("Для меток 0 и 1 ошибка на объекте равна 0 или 1, и её квадрат тоже равен 1,")
print(f"поэтому MAE и MSE совпадают и равны доле ошибок: accuracy = 1 - MAE = {1 - mae:.4f}.")


# ============================================================
# 13. СРАВНЕНИЕ ТЕОРЕТИЧЕСКИХ И ЭМПИРИЧЕСКИХ ЗНАЧЕНИЙ ОТКЛИКА
# ============================================================
# Эмпирическое значение - фактический класс объекта из данных.
# Теоретическое значение - класс, предсказанный моделью.
print("\n" + "=" * 70)
print("ЗАДАЧА 13. СРАВНЕНИЕ ТЕОРЕТИЧЕСКИХ И ЭМПИРИЧЕСКИХ ЗНАЧЕНИЙ")
print("=" * 70)

# Берём по одному наблюдению каждого класса: так сравнение нагляднее.
index_class0 = Y_test[Y_test == 0].index[0]
index_class1 = Y_test[Y_test == 1].index[0]
two = X_test.loc[[index_class0, index_class1]]
two_true = Y_test.loc[[index_class0, index_class1]]
two_pred = model.predict(two)
two_proba = model.predict_proba(two)[:, 1]

print("Значения факторов у двух наблюдений тестовой выборки:")
print(two.to_string())

comparison = pd.DataFrame({
    "цена": data.loc[two.index, PRICE].values,
    "эмпирическое (факт)": two_true.values,
    "теоретическое (модель)": two_pred,
    "доля голосов за класс 1": two_proba.round(4),
    "совпадение": np.where(two_pred == two_true.values, "да", "нет"),
}, index=two.index)
print("\nСравнение:")
print(comparison.to_string())

# Разбор решения: показываем самих соседей и их голоса. Расстояния ищем в
# масштабированном пространстве - именно в нём модель выбирает соседей.
scaler = model.named_steps["standardscaler"]
distances, neighbor_positions = knn.kneighbors(scaler.transform(two))

SHOW_NEIGHBORS = 10        # в таблицу выводим только ближайших, чтобы она читалась

print("\nРазбор решения: какие соседи выбраны и как они проголосовали")
for position, row_index in enumerate(two.index):
    neighbors = pd.DataFrame({
        "расстояние (масшт.)": distances[position].round(4),
        "класс соседа": Y_train.iloc[neighbor_positions[position]].to_numpy(),
        "цена соседа": data.loc[
            X_train.index[neighbor_positions[position]], PRICE].to_numpy(),
        "до метро, м": X_train.iloc[
            neighbor_positions[position], 2].to_numpy().round(1),
    }, index=X_train.index[neighbor_positions[position]])

    # голоса считаем по ВСЕМ k соседям, а печатаем только ближайших
    votes = neighbors["класс соседа"].value_counts().sort_index()
    print(f"\nНаблюдение №{row_index} (факт: класс {two_true.iloc[position]}, "
          f"цена {data.loc[row_index, PRICE]}):")
    print(f"   ближайшие {SHOW_NEIGHBORS} соседей из {knn.n_neighbors}:")
    print(neighbors.head(SHOW_NEIGHBORS).to_string())
    print(f"   голоса ВСЕХ {knn.n_neighbors} соседей: "
          f"за класс 0 - {votes.get(0, 0)}, за класс 1 - {votes.get(1, 0)}")
    print(f"   прогноз модели: класс {two_pred[position]} "
          f"(доля голосов за класс 1 = {two_proba[position]:.4f})")

print("\nВЫВОД: теоретическое значение отклика сравнивается с эмпирическим.")
print("В отличие от регрессии и дерева, метод k ближайших соседей не строит ни")
print("формулы, ни правил: ответ получается голосованием ближайших объектов")
print("обучающей выборки, и его всегда можно объяснить, показав самих соседей.")


# ============================================================
# 14. ПОЛНЫЙ КОД ПРИВЕДЁН В ПРИЛОЖЕНИИ К ОТЧЁТУ
# ============================================================
# Показываем графики в окнах, если matplotlib нашёл графический бэкенд.
if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "template"):
    print(f"\nГрафики не могут быть показаны в окнах: бэкенд "
          f"'{matplotlib.get_backend()}' неинтерактивный.")
    print(f"Изображения сохранены в папке: {HERE}")
else:
    plt.show()
