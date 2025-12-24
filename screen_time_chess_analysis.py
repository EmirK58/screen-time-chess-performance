# screen_time_chess_analysis.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -----------------------------
# Veri Seti Oluşturma
# -----------------------------
data = {
    "Week": [1, 2, 3, 4],
    "Harmful_Screen_Time": [3.1, 2.8, 2.3, 1.9],  # saat/gün
    "Chess_Accuracy": [68, 71, 76, 80]            # %
}

df = pd.DataFrame(data)

# -----------------------------
# Keşifsel Veri Analizi (EDA)
# -----------------------------
print("Temel İstatistikler:")
print(df.describe())

plt.figure()
plt.bar(df["Week"], df["Harmful_Screen_Time"])
plt.xlabel("Hafta")
plt.ylabel("Zararlı Uygulama Süresi (saat/gün)")
plt.show()

# -----------------------------
# Lineer Regresyon
# -----------------------------
X = df[["Harmful_Screen_Time"]]
y = df["Chess_Accuracy"]

model = LinearRegression()
model.fit(X, y)

print("Model Katsayısı:", model.coef_[0])
print("R^2 Değeri:", model.score(X, y))

plt.figure()
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Zararlı Uygulama Süresi (saat/gün)")
plt.ylabel("Satranç Doğruluk Oranı (%)")
plt.show()
