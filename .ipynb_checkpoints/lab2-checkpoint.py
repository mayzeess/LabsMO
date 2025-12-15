import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === 1. Генерация данных и сохранение в CSV ===
x1 = np.linspace(-3, 3, 500)
x2 = np.linspace(-3, 3, 500)

y = np.tan(x1 + x2) * np.sin(x1)

df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
df.to_csv("data.csv", index=False)

# === 2. Чтение CSV и построение графиков ===
df = pd.read_csv("data.csv")

# y(x1) при фиксированном x2 ≈ 0
df_x2_const = df[np.isclose(df["x2"], 0, atol=0.05)]
plt.figure()
plt.scatter(df_x2_const["x1"], df_x2_const["y"], s=5, label="y(x1)")
plt.xlabel("x1")
plt.ylabel("y")
plt.legend()
plt.title("График y(x1) при x2 ≈ 0")
plt.show()

# y(x2) при фиксированном x1 ≈ 0
df_x1_const = df[np.isclose(df["x1"], 0, atol=0.05)]
plt.figure()
plt.scatter(df_x1_const["x2"], df_x1_const["y"], s=5, color="red", label="y(x2)")
plt.xlabel("x2")
plt.ylabel("y")
plt.legend()
plt.title("График y(x2) при x1 ≈ 0")
plt.show()

# === 3. Статистики ===
print("Среднее значение:")
print(df.mean())

print("\nМинимальное значение:")
print(df.min())

print("\nМаксимальное значение:")
print(df.max())

# === 4. Фильтрация и сохранение в новый CSV ===
x1_mean = df["x1"].mean()
x2_mean = df["x2"].mean()

filtered = df[(df["x1"] < x1_mean) | (df["x2"] < x2_mean)]
filtered.to_csv("filtered_data.csv", index=False)

# === 5. 3D график ===
x1_grid = np.linspace(-3, 3, 100)
x2_grid = np.linspace(-3, 3, 100)
X1, X2 = np.meshgrid(x1_grid, x2_grid)
Y = np.tan(X1 + X2) * np.sin(X1)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X1, X2, Y, cmap="viridis")

ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("y")
ax.set_title("3D график y(x1, x2)")
plt.show()
