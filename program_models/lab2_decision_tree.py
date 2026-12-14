# -*- coding: utf-8 -*-
"""
Лабораторная работа №2 (задание 5)
Решение задачи классификации методом деревьев решений.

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
    train_test_split,         # разбиение на обучающую и тестовую выборки
    cross_val_score,          # кросс-валидация для подбора глубины дерева
    StratifiedKFold,          # разбиение для кросс-валидации с учётом классов
)
from sklearn.tree import (
    DecisionTreeClassifier,   # сама модель - дерево решений
    plot_tree,                # рисование дерева
    export_text,              # вывод дерева в виде текстовых правил
)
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
# Короткие русские названия - нужны для подписей в таблицах и на графиках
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
print("   No                    - порядковый номер записи")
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

# 6.2 Выбросы. Используем правило межквартильного размаха (IQR):
# выбросом считается значение за пределами [Q1 - 1.5*IQR; Q3 + 1.5*IQR],
# где Q1 и Q3 - первый и третий квартили, IQR = Q3 - Q1.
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

# Переменная отклика должна быть категориальной: дерево решает задачу
# классификации. Цена в данных непрерывна, поэтому переводим её в два класса
# по медиане: дороже медианы - класс 1 (дорогое), иначе класс 0 (дешёвое).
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
print(f"     ({data[PRICE].corr(data['X3 distance to the nearest MRT station']):+.3f}) и число магазинов рядом")
print(f"     ({data[PRICE].corr(data['X4 number of convenience stores']):+.3f}), слабее всего - дата сделки")
print(f"     ({data[PRICE].corr(data['X1 transaction date']):+.3f}); при этом дерево решений само отбирает")
print("     информативные признаки, поэтому оставляем все шесть.")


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
print(f"Число факторов m = {len(FACTORS)} > 2, поэтому построить облако точек")
print("по всем факторам нельзя: потребовалось бы семимерное пространство.")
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
fig.savefig(HERE / "lab2_p9_scatter.png", dpi=120)
print("График сохранён: lab2_p9_scatter.png")


# ============================================================
# 10. ОТДЕЛЕНИЕ ПЕРЕМЕННОЙ ОТКЛИКА ОТ ДАННЫХ
# ============================================================
# Из таблицы удаляем столбец с прогнозными значениями (цену), а также
# служебный столбец No. Остаётся матрица факторов X, по которой обучается
# модель. Переменная отклика Y хранится отдельно.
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
# 11. ПОСТРОЕНИЕ НАТРЕНИРОВАННОЙ МОДЕЛИ DecisionTreeClassifier
# ============================================================
print("\n" + "=" * 70)
print("ЗАДАЧА 11. ПОСТРОЕНИЕ МОДЕЛИ ДЕРЕВА РЕШЕНИЙ")
print("=" * 70)

# 11.1 Сначала строим дерево без ограничений, чтобы увидеть его поведение.
tree_full = DecisionTreeClassifier(random_state=9)
tree_full.fit(X_train, Y_train)
print("Дерево без ограничения глубины:")
print(f"   глубина = {tree_full.get_depth()}, листьев = {tree_full.get_n_leaves()}")
print(f"   точность на обучающей выборке = {tree_full.score(X_train, Y_train):.4f}")
print(f"   точность на тестовой выборке  = {tree_full.score(X_test, Y_test):.4f}")
print("   Разрыв между обучающей и тестовой выборками велик: дерево растёт до")
print("   почти полного запоминания обучающих данных, то есть переобучается.")

# 11.2 Подбираем глубину по кросс-валидации НА ОБУЧАЮЩЕЙ выборке.
# Тестовая выборка при подборе не используется: иначе оценка качества
# окажется завышенной, ведь модель будет подогнана под тест.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
print("\nПодбор максимальной глубины по кросс-валидации (5 блоков):")
scores = {}
for depth in range(1, 11):
    candidate = DecisionTreeClassifier(max_depth=depth, random_state=9)
    scores[depth] = cross_val_score(candidate, X_train, Y_train, cv=cv).mean()
    print(f"   max_depth = {depth:2d}   средняя точность на кросс-валидации = {scores[depth]:.4f}")

best_depth = max(scores, key=scores.get)
print(f"\nЛучшая глубина: max_depth = {best_depth} (точность {scores[best_depth]:.4f})")

# 11.3 Итоговая модель с подобранной глубиной.
model = DecisionTreeClassifier(max_depth=best_depth, random_state=9)
model.fit(X_train, Y_train)

train_acc = model.score(X_train, Y_train)
test_acc = model.score(X_test, Y_test)
print("\nИтоговая модель:")
print(f"   глубина = {model.get_depth()}, листьев = {model.get_n_leaves()}")
print(f"   точность на обучающей выборке = {train_acc:.4f}")
print(f"   точность на тестовой выборке  = {test_acc:.4f}")
print("\nВЫВОД: ограничение глубины уменьшает разрыв между обучающей и тестовой")
print("выборками, то есть снижает переобучение. Дерево строит правила вида")
print("«признак <= порог», последовательно деля выборку на всё более однородные")
print("части, и само отбирает информативные признаки.")


# ============================================================
# 12. ИССЛЕДОВАНИЕ ДЕРЕВА РЕШЕНИЙ И ЕГО ГРАФИК
# ============================================================
print("\n" + "=" * 70)
print("ЗАДАЧА 12. ИССЛЕДОВАНИЕ ДЕРЕВА РЕШЕНИЙ")
print("=" * 70)
print(f"Глубина дерева: {model.get_depth()}")
print(f"Число листьев: {model.get_n_leaves()}")
print(f"Всего узлов: {model.tree_.node_count}")

# Важность признака - суммарное уменьшение неоднородности (критерий Джини)
# по всем разбиениям, где этот признак использован.
importance = pd.Series(model.feature_importances_, index=[FACTORS_RU[f] for f in FACTORS])
print("\nВажность признаков:")
print(importance.sort_values(ascending=False).round(4).to_string())

print("\nПравила дерева в текстовом виде:")
print(export_text(model, feature_names=[FACTORS_RU[f] for f in FACTORS]))

# График дерева: глубина небольшая, поэтому дерево помещается на рисунок.
fig, ax = plt.subplots(figsize=(20, 11))
plot_tree(
    model,
    feature_names=[FACTORS_RU[f] for f in FACTORS],
    class_names=["дешёвое", "дорогое"],
    filled=True,            # цвет узла показывает преобладающий класс
    rounded=True,
    fontsize=8,
    ax=ax,
)
ax.set_title("Задача 12. Дерево решений", fontsize=14)
fig.tight_layout()
fig.savefig(HERE / "lab2_p12_tree.png", dpi=130)
print("График дерева сохранён: lab2_p12_tree.png")


# ============================================================
# 13. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ
# ============================================================
Y_pred = model.predict(X_test)
Y_proba = model.predict_proba(X_test)[:, 1]

mae = mean_absolute_error(Y_test, Y_pred)
mse = mean_squared_error(Y_test, Y_pred)
acc = accuracy_score(Y_test, Y_pred)

print("\n" + "=" * 70)
print("ЗАДАЧА 13. ОЦЕНКИ ОШИБКИ И КАЧЕСТВО МОДЕЛИ")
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
# 14. СРАВНЕНИЕ ТЕОРЕТИЧЕСКИХ И ЭМПИРИЧЕСКИХ ЗНАЧЕНИЙ ОТКЛИКА
# ============================================================
# Эмпирическое значение - фактический класс объекта из данных.
# Теоретическое значение - класс, предсказанный моделью.
print("\n" + "=" * 70)
print("ЗАДАЧА 14. СРАВНЕНИЕ ТЕОРЕТИЧЕСКИХ И ЭМПИРИЧЕСКИХ ЗНАЧЕНИЙ")
print("=" * 70)

# Берём по одному наблюдению каждого класса: так сравнение нагляднее,
# чем на двух объектах одного класса.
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

# Путь объекта по дереву: какие правила привели к ответу.
feature_id = model.tree_.feature
threshold_value = model.tree_.threshold
node_path = model.decision_path(two)
leaf_id = model.apply(two)
names_ru = [FACTORS_RU[f] for f in FACTORS]

for position, row_index in enumerate(two.index):
    print(f"\nПуть наблюдения №{row_index} по дереву:")
    nodes = node_path.indices[node_path.indptr[position]:node_path.indptr[position + 1]]
    for node in nodes:
        if node == leaf_id[position]:
            print(f"   лист: класс {two_pred[position]}")
            continue
        value = two.iloc[position, feature_id[node]]
        sign = "<=" if value <= threshold_value[node] else ">"
        print(f"   {names_ru[feature_id[node]]} = {value:.4f} {sign} {threshold_value[node]:.4f}")

print("\nВЫВОД: для обоих наблюдений теоретическое значение отклика сравнивается")
print("с эмпирическим. Дерево даёт ответ по цепочке простых правил вида")
print("«признак <= порог», и эту цепочку можно проследить для каждого объекта.")


# ============================================================
# 15. ПОЛНЫЙ КОД ПРИВЕДЁН В ПРИЛОЖЕНИИ К ОТЧЁТУ
# ============================================================
# Показываем графики в окнах, если matplotlib нашёл графический бэкенд.
if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "template"):
    print(f"\nГрафики не могут быть показаны в окнах: бэкенд "
          f"'{matplotlib.get_backend()}' неинтерактивный.")
    print(f"Изображения сохранены в папке: {HERE}")
else:
    plt.show()
