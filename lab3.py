import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error


DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "ticdata2000.txt")


def load_ticdata(path):
    #читаем ticdata2000.txt
    for sep in [r'\s+']:
        try:
            df = pd.read_csv(path, sep=sep, header=None, engine='python')
            if df.shape[1] >= 86:
                df = df.iloc[:, :86]
                return df
        except Exception:
            pass
    raise ValueError('Error')

#разделяем исходную выборку
def train_test(x, y, train_fraction=0.7, seed=None):
    n = x.shape[0]
    rng = np.random.RandomState(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    split = int(n * train_fraction)
    train_idx = indices[:split]
    test_idx = indices[split:]
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]


def metrics(y_true, y_pred):
    return {
        'r2': r2_score(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred))
    }


def linear_regression(x_train, x_test, y_train, y_test):
    lr = LinearRegression()
    lr.fit(x_train, y_train)
    y_tr_pred = lr.predict(x_train)
    y_te_pred = lr.predict(x_test)
    return metrics(y_train, y_tr_pred), metrics(y_test, y_te_pred)



def polynomial(x_train, y_train, degrees=[1, 2], true_degree=3):
    x_plot_feat = x_train[:, :1]
    x_plot_line = np.linspace(x_plot_feat.min(), x_plot_feat.max(), 200).reshape(-1, 1)

    poly_true = PolynomialFeatures(degree=true_degree, include_bias=False) #создаём генератор полиномиальных признаков
    scaler_true = StandardScaler()
    xtr_true = poly_true.fit_transform(x_plot_feat)
    xtr_true = scaler_true.fit_transform(xtr_true)
    lr_true = LinearRegression() #обучаем линейную регрессию
    lr_true.fit(xtr_true, y_train) #модель линейной регрессии
    xplot_true = poly_true.transform(x_plot_line)
    xplot_true = scaler_true.transform(xplot_true)
    y_true_plot = lr_true.predict(xplot_true)

    for deg in degrees:
        poly_all = PolynomialFeatures(degree=deg, include_bias=False)
        x_all_poly = poly_all.fit_transform(x_train)
        scaler_all = StandardScaler()
        x_all_poly_scaled = scaler_all.fit_transform(x_all_poly)
        lr_all = LinearRegression()
        lr_all.fit(x_all_poly_scaled, y_train)

        y_pred_all = lr_all.predict(x_all_poly_scaled)
        r2 = r2_score(y_train, y_pred_all)
        rmse = np.sqrt(mean_squared_error(y_train, y_pred_all))
        print(f"Degree={deg} -> R2: {r2:.4f}, MSE: {rmse:.4f}")

        poly_plot = PolynomialFeatures(degree=deg, include_bias=False)
        x_plot_poly = poly_plot.fit_transform(x_plot_feat)
        scaler_plot = StandardScaler()
        x_plot_poly_scaled = scaler_plot.fit_transform(x_plot_poly)
        lr_plot = LinearRegression()
        lr_plot.fit(x_plot_poly_scaled, y_train)

        xplot_line_poly = poly_plot.transform(x_plot_line)
        xplot_line_poly_scaled = scaler_plot.transform(xplot_line_poly)
        y_plot_pred = lr_plot.predict(xplot_line_poly_scaled)

        #построение графика
        plt.figure(figsize=(6, 4))
        plt.plot(x_plot_line[:, 0], y_true_plot, color='blue', label=f'True function (degree={true_degree})')
        plt.plot(x_plot_line[:, 0], y_plot_pred, color='red', label=f'Model (degree={deg})')
        plt.xlabel('Feature')
        plt.ylabel('Target')
        plt.title(f'Polynomial Regression, degree={deg}')
        plt.legend()
        plt.grid(True)
        plt.show()

def regularization(x_train, x_test, y_train, y_test, alphas=None):

    if alphas is None:
        alphas = np.logspace(-4, 4, 10)  #автоматически 10 значений от 1e-4 до 1e4

    ridge_train = []
    ridge_test = []
    lasso_train = []
    lasso_test = []

    #стандартизируем данные
    scaler = StandardScaler()
    xtr_scaled = scaler.fit_transform(x_train)
    xte_scaled = scaler.transform(x_test)

    for a in alphas:
        # Ridge
        ridge = Ridge(alpha=a, random_state=42, max_iter=10000)
        ridge.fit(xtr_scaled, y_train)
        ridge_train.append(r2_score(y_train, ridge.predict(xtr_scaled)))
        ridge_test.append(r2_score(y_test, ridge.predict(xte_scaled)))

        # Lasso
        lasso = Lasso(alpha=a, random_state=42, max_iter=10000)

        lasso.fit(xtr_scaled, y_train)
        lasso_train.append(r2_score(y_train, lasso.predict(xtr_scaled)))
        lasso_test.append(r2_score(y_test, lasso.predict(xte_scaled)))

    return alphas, (ridge_train, ridge_test), (lasso_train, lasso_test)


def regularization_results(alphas, ridge_scores, lasso_scores):
    ridge_train, ridge_test = ridge_scores
    lasso_train, lasso_test = lasso_scores

    #ridge
    plt.figure(figsize=(8,5))
    plt.semilogx(alphas, ridge_train, marker='o', label='Ridge Train R²')
    plt.semilogx(alphas, ridge_test, marker='o', label='Ridge Test R²')
    plt.xlabel('Alpha')
    plt.ylabel('R²')
    plt.title('Ridge Regression: R^2 vs Alpha')
    plt.grid(True)
    plt.legend()
    plt.show()

    #lasso
    plt.figure(figsize=(8,5))
    plt.semilogx(alphas, lasso_train, marker='o', label='Lasso Train R²')
    plt.semilogx(alphas, lasso_test, marker='o', label='Lasso Test R²')
    plt.xlabel('Alpha')
    plt.ylabel('R²')
    plt.title('Lasso Regression: R^2 vs Alpha')
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == '__main__':

    df = load_ticdata(DATA_FILE)
    print("Данные:", df.shape)

    y = df.iloc[:, 0].values.astype(float)
    x = df.iloc[:, 1:].values.astype(float)

    x_train, x_test, y_train, y_test = train_test(x, y, train_fraction=0.7, seed=42)
    print("Training set / Test set:", x_train.shape[0], x_test.shape[0])

    #линейная регрессия
    scaler = StandardScaler()
    xtr_scaled = scaler.fit_transform(x_train)
    xte_scaled = scaler.transform(x_test)

    train_metrics, test_metrics = linear_regression(xtr_scaled, xte_scaled, y_train, y_test)
    print("Линейная регрессия:")
    print(" Train R2: {:.4f}, MSE: {:.4f}".format(train_metrics['r2'], train_metrics['rmse']))
    print(" Test  R2: {:.4f}, MSE: {:.4f}".format(test_metrics['r2'], test_metrics['rmse']))

    print("\nПолиномиальные функции:")
    polynomial(x_train, y_train)

    alphas, ridge_scores, lasso_scores = regularization(x_train, x_test, y_train, y_test)
    regularization_results(alphas, ridge_scores, lasso_scores)

    print('\nРабота программы завершена.\n')
