
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(base_dir, "data", "train.csv")

df = pd.read_csv(train_path)

# 1. Numerikus változók szélsőértékei
print("========== MINIMUM ES MAXIMUM ==========")

numeric_columns = df.select_dtypes(
    include=["number"]
).columns

print(df[numeric_columns].agg(["min", "max"]).T)

# 2. CIBIL score vizsgálata
print("\n========== CIBIL SCORE ==========")

print(df["cibil_score"].describe(
    percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
))

print("\n300 alatti értékek:")
print(((df["cibil_score"] < 300) & df["cibil_score"].notna()).sum())

print("\n900 feletti értékek:")
print(((df["cibil_score"] > 900) & df["cibil_score"].notna()).sum())

# 3. Nulla értékek vizsgálata
print("\n========== NULLA ERTEKEK ==========")

for column in numeric_columns:
    if column not in ["id", "loan_status"]:
        print(column, ":", (df[column] == 0).sum())

# 4. Numerikus változók korrelációja a célváltozóval
print("\n========== KORRELACIO A LOAN STATUS-SZAL ==========")

correlation = df[numeric_columns].corr()

print(
    correlation["loan_status"]
    .drop("loan_status")
    .sort_values(ascending=False)
)

# 5. Változók mediánja hitelstátusz szerint
print("\n========== MEDIAN ERTEKEK STATUS SZERINT ==========")

print(
    df.groupby("loan_status")[numeric_columns]
    .median()
    .T
)

# 6. CIBIL score eloszlása
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="cibil_score",
    hue="loan_status",
    bins=40,
    kde=True,
    element="step"
)

plt.title("CIBIL score eloszlasa hitelstatusz szerint")
plt.xlabel("CIBIL score")
plt.ylabel("Rekordok")
plt.tight_layout()

plt.savefig(
    os.path.join(base_dir, "cibil_distribution.png")
)

plt.show()

# 7. Hitelösszeg és jövedelem kapcsolata
plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="income_annum",
    y="loan_amount",
    hue="loan_status",
    alpha=0.4
)

plt.title("Eves jovedelem es hitelosszeg kapcsolata")
plt.xlabel("Eves jovedelem")
plt.ylabel("Hitelosszeg")
plt.tight_layout()

plt.savefig(
    os.path.join(base_dir, "income_loan_relationship.png")
)

plt.show()
