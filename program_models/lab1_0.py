import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, accuracy_score, confusion_matrix, classification_report, roc_auc_score)


from paths import dataset, PROJECT_ROOT


PLOTS = PROJECT_ROOT

pd.set_option("display.width", 200)
pd.set_option('display.max_columns', 20)


# Пункт 5 Загрузка данных и их вывод на печать
df = pd.read_excel(dataset("Real estate valuation data set.xlsx"))

print("=" * 70)
print("П.5 Исходные данные")
print("=" * 70)
print(f"Размер таблицы: {df.shape[0]} строк, {df.shape[1]} столбцов\n")
print("Первые 10 наблюдений: ")
print(df.head(10).to_string())
print("\nОписательная статистика: ")
print(df.describe().to_string())
print(f"\nПропущенных значений: {df.isna().sum().sum()}")


