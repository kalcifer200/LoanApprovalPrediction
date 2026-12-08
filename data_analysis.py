
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Projekt elérési útja
base_dir = os.path.dirname(os.path.abspath(__file__))

train_path = os.path.join(base_dir, "data", "train.csv")
test_path = os.path.join(base_dir, "data", "test.csv")

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# 1. Hiányzó értékek százalékos aránya
print("\n========== HIANYZO ADATOK ARANYA ==========")

missing = train_df.isnull().mean() * 100
missing = missing[missing > 0].sort_values(ascending=False)

print(missing.round(2))

# 2. Kategóriák lehetséges értékei
print("\n========== KATEGORIKUS VALTOZOK ==========")

categorical_columns = train_df.select_dtypes(
    include=["object", "str"]
).columns

for column in categorical_columns:
    print(f"\n{column}:")
    print(train_df[column].value_counts(dropna=False))

# 3. Numerikus változók tartománya
print("\n========== NUMERIKUS VALTOZOK ==========")

numeric_columns = train_df.select_dtypes(
    include=["number"]
).columns

print(train_df[numeric_columns].describe().round(2).T)

# 4. Célváltozó eloszlása
print("\n========== LOAN STATUS ==========")

print(train_df["loan_status"].value_counts())
print(
    train_df["loan_status"].value_counts(normalize=True) * 100
)

# 5. Train és Test oszlopainak összehasonlítása
print("\n========== TRAIN TEST OSSZEHASONLITAS ==========")

print("Train oszlopok:", len(train_df.columns))
print("Test oszlopok:", len(test_df.columns))

print(
    "Train-ben található, de Test-ben nem:",
    set(train_df.columns) - set(test_df.columns)
)

print(
    "Test-ben található, de Train-ben nem:",
    set(test_df.columns) - set(train_df.columns)
)

# 6. Hiányzó értékek grafikonja
plt.figure(figsize=(12, 6))

missing_counts = train_df.isnull().sum()
missing_counts = missing_counts[missing_counts > 0]

sns.barplot(
    x=missing_counts.index,
    y=missing_counts.values
)

plt.title("Hiányzó értékek oszloponként")
plt.xlabel("Oszlop")
plt.ylabel("Hiányzó értékek száma")
plt.xticks(rotation=60)
plt.tight_layout()

plt.savefig(
    os.path.join(base_dir, "missing_values.png")
)

plt.show()

# 7. Célváltozó grafikonja
plt.figure(figsize=(7, 5))

sns.countplot(
    data=train_df,
    x="loan_status"
)

plt.title("Hitelkérelmek eloszlása")
plt.xlabel("Hitel státusza")
plt.ylabel("Rekordok száma")
plt.tight_layout()

plt.savefig(
    os.path.join(base_dir, "loan_status.png")
)

plt.show()

# 8. Korrelációs mátrix
plt.figure(figsize=(12, 9))

correlation = train_df.select_dtypes(
    include=["number"]
).corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Korrelációs mátrix")
plt.tight_layout()

plt.savefig(
    os.path.join(base_dir, "correlation_matrix.png")
)

plt.show()
