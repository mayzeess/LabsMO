import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


data = np.loadtxt("synthetic_control.data")
print(data.shape)

#масштабирование
scaler = StandardScaler()
X = scaler.fit_transform(data)


def safe_silhouette(labels, X):
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return None
    return silhouette_score(X, labels)

print("Насколько хорошо объекты распределены по группам (кластерам)")
kmeans = KMeans(n_clusters=6, random_state=42)
labels_kmeans = kmeans.fit_predict(X)
score_kmeans = safe_silhouette(labels_kmeans, X)
print("KMeans:", score_kmeans)


agg = AgglomerativeClustering(n_clusters=6)
labels_agg = agg.fit_predict(X)
score_agg = safe_silhouette(labels_agg, X)
print("Agglomerative Clustering:", score_agg)


gmm = GaussianMixture(n_components=6, random_state=42, n_init=5)
gmm.fit(X)
labels_gmm = gmm.predict(X)
score_gmm = safe_silhouette(labels_gmm, X)
print("Gaussian Mixture:", score_gmm)


pca = PCA(n_components=2, random_state=42)
X2 = pca.fit_transform(X)

def plot_clusters(X2, labels, title):
    plt.figure(figsize=(6, 5))
    plt.scatter(X2[:, 0], X2[:, 1], c=labels, s=15)
    plt.title(title)
    plt.grid(True)
    plt.show()


plot_clusters(X2, labels_kmeans, "KMeans")
plot_clusters(X2, labels_agg, "Agglomerative Clustering")
plot_clusters(X2, labels_gmm, "Gaussian Mixture")