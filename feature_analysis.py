
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(base_dir, "data", "train.csv")

df = pd.read_csv(train_path)

# Kategóriák tisztítása
for column in ["education", "self_employed"]:
    df[column] = df[column].str.strip()

# ID elhagyása
df = df.drop(columns=["id"])

# 1. Átlagok összehasonlítása hitelstátusz szerint

print("========== ÁTLAGÉRTÉKEK STÁTUSZ SZERINT ==========")

print(
    df.groupby("loan_status")
    .mean(numeric_only=True)
    .T.round(2)
)

# 2. Kategóriás változók vizsgálata

print("\n========== EDUCATION ÉS LOAN STATUS ==========")

print(
    pd.crosstab(
        df["education"],
        df["loan_status"],
        normalize="index"
    ).round(3)
)

print("\n========== SELF EMPLOYED ÉS LOAN STATUS ==========")

print(
    pd.crosstab(
        df["self_employed"],
        df["loan_status"],
        normalize="index"
    ).round(3)
)

# 3. CIBIL score eloszlás státusz szerint

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="loan_status",
    y="cibil_score"
)

plt.title("CIBIL score eloszlása hitelstátusz szerint")
plt.xlabel("Loan status (0 = elutasítva, 1 = jóváhagyva)")
plt.ylabel("CIBIL score")

plt.tight_layout()
plt.savefig("cibil_comparison.png")
plt.show()

# 4. Income és loan amount összehasonlítása

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="income_annum",
    y="loan_amount",
    hue="loan_status",
    alpha=0.5
)

plt.title("Éves jövedelem és hitelösszeg kapcsolata")
plt.tight_layout()
plt.savefig("income_loan_comparison.png")
plt.show()

print("\nAz elemzés befejeződött.")
