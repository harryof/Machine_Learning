# -*- coding: utf-8 -*-
"""
Лабораторная работа №3 (задание 3)
Решение задачи классификации наивным байесовским классификатором.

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

from sklearn.model_selection import train_test_split      # разбиение выборки
from sklearn.naive_bayes import GaussianNB                # наивный байесовский классификатор
from sklearn.tree import DecisionTreeClassifier           # дерево решений - только для сравнения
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

# Наивный байесовский классификатор решает задачу классификации, поэтому
# переменная отклика должна быть категориальной. Цена непрерывна, переводим
# её в два класса по медиане: дороже медианы - класс 1 (дорогое жильё).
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
print("   - наивный байесовский классификатор оценивает каждый признак отдельно,")
print("     поэтому лишних признаков для него не бывает: оставляем все шесть.")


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
fig.savefig(HERE / "lab3_p9_scatter.png", dpi=120)
print("График сохранён: lab3_p9_scatter.png")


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
# 11. ПОСТРОЕНИЕ НАТРЕНИРОВАННОЙ МОДЕЛИ НАИВНОГО БАЙЕСА
# ============================================================
# GaussianNB - гауссовский наивный байесовский классификатор. Он считает,
# что внутри каждого класса признаки независимы друг от друга и распределены
# нормально. Обучение сводится к вычислению среднего и дисперсии каждого
# признака в каждом классе, а также долей самих классов (априорных вероятностей).
model = GaussianNB()
model.fit(X_train, Y_train)

train_acc = model.score(X_train, Y_train)
test_acc = model.score(X_test, Y_test)

print("\n" + "=" * 70)
print("ЗАДАЧА 11. ПОСТРОЕНИЕ МОДЕЛИ НАИВНОГО БАЙЕСА")
print("=" * 70)
print("Модель обучена:", model)
print(f"Классы модели: {model.classes_}")
print(f"\nТочность на обучающей выборке = {train_acc:.4f}")
print(f"Точность на тестовой выборке  = {test_acc:.4f}")

print("\nАприорные вероятности классов (доли классов в обучающей выборке):")
for cls, prior in zip(model.classes_, model.class_prior_):
    print(f"   класс {cls}: {prior:.4f}")

# Обученные параметры: среднее и стандартное отклонение каждого признака
# внутри каждого класса. Именно из них модель считает вероятности.
print("\nСредние значения признаков внутри каждого класса:")
means = pd.DataFrame(model.theta_, index=["класс 0 (дешёвое)", "класс 1 (дорогое)"],
                     columns=[FACTORS_RU[f] for f in FACTORS])
print(means.round(3).T.to_string())

print("\nСтандартные отклонения признаков внутри каждого класса:")
stds = pd.DataFrame(np.sqrt(model.var_), index=["класс 0 (дешёвое)", "класс 1 (дорогое)"],
                    columns=[FACTORS_RU[f] for f in FACTORS])
print(stds.round(3).T.to_string())

print("\nВЫВОД: разделение классов обеспечивают прежде всего расстояние до метро")
print(f"(в среднем {means.iloc[0, 2]:.0f} м у дешёвого жилья против {means.iloc[1, 2]:.0f} м у дорогого)")
print(f"и число магазинов рядом ({means.iloc[0, 3]:.1f} против {means.iloc[1, 3]:.1f}).")
print("Средние значения даты сделки у классов почти совпадают, поэтому этот")
print("признак для разделения классов практически бесполезен.")
print("\nОграничение метода: он предполагает независимость признаков внутри класса,")
print("хотя расстояние до метро и число магазинов связаны (корреляция -0.541),")
print("а также нормальность их распределения, что для числа магазинов - упрощение.")
print("Тем не менее на практике метод часто работает хорошо и при нарушении этих условий.")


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

# Сравнение с деревом решений из задания 5. Сравнение корректно: данные
# подготовлены одинаково и разбиение то же самое (test_size=0.2, random_state=9).
tree = DecisionTreeClassifier(max_depth=4, random_state=9).fit(X_train, Y_train)
print("Сравнение с деревом решений на тех же данных и том же разбиении:")
print(pd.DataFrame({
    "accuracy": [acc, tree.score(X_test, Y_test)],
    "ROC-AUC": [roc_auc_score(Y_test, Y_proba),
                roc_auc_score(Y_test, tree.predict_proba(X_test)[:, 1])],
}, index=["наивный Байес", "дерево решений (max_depth=4)"]).round(4).to_string())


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
    "вероятность класса 1": two_proba.round(4),
    "совпадение": np.where(two_pred == two_true.values, "да", "нет"),
}, index=two.index)
print("\nСравнение:")
print(comparison.to_string())

# Разбор решения: вклад каждого признака в итоговый ответ.
# Для каждого признака считаем логарифм плотности нормального распределения
# при параметрах класса 1 и класса 0. Разность показывает, за какой класс
# говорит признак: положительная - за класс 1, отрицательная - за класс 0.
def log_normal(value, mean, var):
    return -0.5 * np.log(2 * np.pi * var) - (value - mean) ** 2 / (2 * var)

print("\nВклад признаков в решение (разность логарифмов в пользу класса 1):")
for position, row_index in enumerate(two.index):
    values = two.iloc[position].to_numpy()
    contribution = (log_normal(values, model.theta_[1], model.var_[1])
                    - log_normal(values, model.theta_[0], model.var_[0]))
    prior_part = np.log(model.class_prior_[1]) - np.log(model.class_prior_[0])
    total = prior_part + contribution.sum()

    table = pd.DataFrame({
        "значение": values,
        "вклад": contribution.round(4),
        "говорит за": np.where(contribution > 0, "дорогое", "дешёвое"),
    }, index=[FACTORS_RU[f] for f in FACTORS])
    print(f"\nНаблюдение №{row_index}:")
    print(table.to_string())
    print(f"   вклад априорных вероятностей: {prior_part:+.4f}")
    print(f"   итого: {total:+.4f}  ->  класс {1 if total > 0 else 0}")

    # Проверка: та же величина, посчитанная самой моделью
    log_proba = model.predict_log_proba(two.iloc[[position]])[0]
    print(f"   проверка по модели: {log_proba[1] - log_proba[0]:+.4f}")

print("\nВЫВОД: теоретическое значение отклика сравнивается с эмпирическим.")
print("Ответ модели складывается из вкладов отдельных признаков: каждый из них")
print("говорит в пользу того класса, к среднему значению которого ближе.")


# ============================================================
# 14. ПОЛНЫЙ КОД ПРИВЕДЁН В ПРИЛОЖЕНИИ К ОТЧЁТУ
# ============================================================
# Показываем графики в окнах, если matplotlib нашёл графический бэкенд.
if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "template"):
    print(f"\nГрафик не может быть показан в окне: бэкенд "
          f"'{matplotlib.get_backend()}' неинтерактивный.")
    print(f"Изображение сохранено в папке: {HERE}")
else:
    plt.show()
