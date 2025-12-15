import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
import warnings

warnings.filterwarnings("ignore")
DATA_DIR = "data"
LEARN_DIR = os.path.join(DATA_DIR, "learn")
TEST_DIR  = os.path.join(DATA_DIR, "test")

OUT_DIR = "."
RANDOM_STATE = 42

def parse_file(path):
    lines = []
    with open(path, "r") as f:
        for raw in f:
            parts = raw.strip().split()
            try:
                x1, y1, x2, y2 = map(float, parts[3:7])
                length = float(parts[7])
                angle = float(parts[8])
            except ValueError:
                continue
            lines.append((x1, y1, x2, y2, length, angle))
    arr = np.array(lines)
    x1, y1, x2, y2, lengths, angles = arr[:,0], arr[:,1], arr[:,2], arr[:,3], arr[:,4], arr[:,5]

    feats = {
        "n_lines": len(lines),
        "mean_length": float(lengths.mean()),
        "std_length": float(lengths.std()),
        "min_length": float(lengths.min()),
        "max_length": float(lengths.max()),
        "mean_angle": float(angles.mean()),
        "std_angle": float(angles.std()),
        "min_x": float(min(x1.min(), x2.min())),
        "max_x": float(max(x1.max(), x2.max())),
        "min_y": float(min(y1.min(), y2.min())),
        "max_y": float(max(y1.max(), y2.max())),
    }
    feats["width"] = feats["max_x"] - feats["min_x"]
    feats["height"] = feats["max_y"] - feats["min_y"]
    feats["aspect"] = feats["height"] / feats["width"] if feats["width"] != 0 else 0.0
    feats["median_length"] = float(np.median(lengths))
    feats["angle_range"] = float(angles.max() - angles.min())
    return feats

def load_dataset_from_folder(folder):
    data, labels = [], []
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        feats = parse_file(path)
        data.append(feats)
        labels.append(fname[0].lower())
    return pd.DataFrame(data), np.array(labels)

# Загружаем файлы из data/learn и data/test
X_train, y_train = load_dataset_from_folder(LEARN_DIR)
X_test,  y_test  = load_dataset_from_folder(TEST_DIR)

print("Загружены данные:")
print(" Обучающая выборка:", X_train.shape, " Тестовая выборка:", X_test.shape)

# Масштабирование признаков
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print("\nБазовое обучение")
p_base = Perceptron(max_iter=1000, tol=1e-3, random_state=RANDOM_STATE)
p_base.fit(X_train_s, y_train)
print("Perceptron - точность на обучении: {:.4f}  точность на тесте: {:.4f}".format(
    p_base.score(X_train_s, y_train), p_base.score(X_test_s, y_test)
))

mlp_base = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=RANDOM_STATE)
mlp_base.fit(X_train_s, y_train)
print("MLPClassifier  - точность на обучении: {:.4f}  точность на тесте: {:.4f}".format(
    mlp_base.score(X_train_s, y_train), mlp_base.score(X_test_s, y_test)
))

# Сетки параметров
perc_grid = {
    'penalty': [None, 'l2', 'l1'],
    'eta0': [1.0, 0.1, 0.01],
    'alpha': [0.0, 1e-4, 1e-3]
}
mlp_grid = {
    'hidden_layer_sizes': [(50,), (100,), (100,50)],
    'activation': ['relu', 'tanh'],
    'solver': ['adam', 'sgd'],
    'alpha': [1e-5, 1e-4, 1e-3],
    'learning_rate_init': [1e-3, 1e-2]
}

# Поиск по сетке для Персептрона
perc_results = []
for params in ParameterGrid(perc_grid):
    if params['penalty'] is None and params['alpha'] != 0.0:
        continue
    clf = Perceptron(max_iter=2000, tol=1e-4, random_state=RANDOM_STATE,
                     penalty=params['penalty'], eta0=params['eta0'], alpha=params['alpha'])
    clf.fit(X_train_s, y_train)
    test_acc = clf.score(X_test_s, y_test)
    perc_results.append({**params, 'test_acc': test_acc})
perc_df = pd.DataFrame(perc_results).sort_values('test_acc', ascending=False).reset_index(drop=True)
perc_df.to_csv(os.path.join(OUT_DIR, "perceptron_grid_results.csv"), index=False)
print("Лучшие конфигурации Персептрона:")
print(perc_df.head())

# Поиск по сетке для MLP
mlp_results = []
for params in ParameterGrid(mlp_grid):
    clf = MLPClassifier(max_iter=800, random_state=RANDOM_STATE, **params)
    clf.fit(X_train_s, y_train)
    test_acc = clf.score(X_test_s, y_test)
    mlp_results.append({**params, 'test_acc': test_acc})
mlp_df = pd.DataFrame(mlp_results).sort_values('test_acc', ascending=False).reset_index(drop=True)
mlp_df.to_csv(os.path.join(OUT_DIR, "mlp_grid_results.csv"), index=False)
print("Лучшие конфигурации MLP:")
print(mlp_df.head())
