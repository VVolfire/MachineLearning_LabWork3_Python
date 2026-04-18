#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ЛАБОРАТОРНАЯ РАБОТА: КЛАСТЕРИЗАЦИЯ ДАННЫХ
Сравнительный анализ методов: K-means, DBSCAN, Agglomerative Clustering
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, adjusted_rand_score,
    homogeneity_score, completeness_score, v_measure_score
)
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import uniform
import warnings
warnings.filterwarnings('ignore')

# Настройки визуализации
plt.rcParams['figure.figsize'] = [12, 6]
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

# Создание папки для результатов
os.makedirs('clustering_results', exist_ok=True)

print("=" * 80)
print("ЛАБОРАТОРНАЯ РАБОТА: КЛАСТЕРИЗАЦИЯ ДАННЫХ")
print("=" * 80)

# ============================================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ============================================================

def load_and_prepare_data(dataset_choice):
    """Загрузка и предобработка выбранного датасета"""
    
    if dataset_choice == 1:
        # Лесные пожары в Алжире
        filename = 'Algerian_forest_fires_dataset_UPDATE_mod.csv'
        df = pd.read_csv(filename)
        
        # Удаляем неинформативные колонки
        drop_cols = ['day', 'month', 'year'] if 'day' in df.columns else []
        if drop_cols:
            df = df.drop(columns=drop_cols)
        
        # Целевая переменная (для внешней оценки)
        target_col = 'Classes'
        y_true = df[target_col].copy()
        
        # Преобразование строковых меток в числа
        if y_true.dtype == 'object':
            mapping = {cls: i for i, cls in enumerate(sorted(y_true.unique()))}
            y_true = y_true.map(mapping)
        
        # Признаки
        X = df.drop(columns=[target_col])
        dataset_name = "Лесные пожары в Алжире"
        has_labels = True
        
    elif dataset_choice == 2:
        # Zoo Dataset
        filename = 'zoo.csv'
        df = pd.read_csv(filename)
        
        print(f"  Исходные колонки: {list(df.columns)}")
        
        # Принудительно удаляем колонку с названиями животных (если есть)
        if 'animal_name' in df.columns:
            df = df.drop(columns=['animal_name'])
            print("  Удалена колонка 'animal_name'")
        
        # Целевая переменная (тип животного)
        target_col = 'type'
        y_true = df[target_col].copy()
        
        # Признаки - ВСЕ остальные колонки
        X = df.drop(columns=[target_col])
        
        # ПРИНУДИТЕЛЬНОЕ УДАЛЕНИЕ ВСЕХ НЕЧИСЛОВЫХ КОЛОНОК
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
        
        if len(non_numeric_cols) > 0:
            print(f"  Удаляю нечисловые колонки: {list(non_numeric_cols)}")
            X = X[numeric_cols]
        
        dataset_name = "Zoo (классификация животных)"
        has_labels = True
        
    elif dataset_choice == 3:
        # Wine Recognition
        filename = 'wine.csv'
        df = pd.read_csv(filename)
        
        # Целевая переменная (регион вина)
        target_col = 'Wine'
        y_true = df[target_col].copy()
        
        # Признаки
        X = df.drop(columns=[target_col])
        dataset_name = "Wine (регионы вин)"
        has_labels = True
    
    else:
        raise ValueError("Неверный выбор датасета")
    
    # Удаление пропусков
    if X.isnull().sum().sum() > 0:
        print(f"  Обнаружено пропусков: {X.isnull().sum().sum()}")
        X = X.dropna()
        y_true = y_true[X.index]
    
    # Финальная проверка: все ли колонки числовые
    print(f"  Признаки после обработки: {list(X.columns)}")
    print(f"  Типы данных: {X.dtypes.value_counts().to_dict()}")
    
    # Стандартизация признаков
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    print(f"\n{'='*50}")
    print(f"ДАТАСЕТ: {dataset_name}")
    print(f"{'='*50}")
    print(f"  - Количество образцов: {X_scaled.shape[0]}")
    print(f"  - Количество признаков: {X_scaled.shape[1]}")
    print(f"  - Количество классов (реальных): {len(np.unique(y_true)) if has_labels else 'неизвестно'}")
    
    return X_scaled, y_true, dataset_name, has_labels

# Выбор датасета
print("\n[1] ВЫБОР ДАТАСЕТА")
print("-" * 50)
print("Доступные датасеты:")
print("  1. Лесные пожары в Алжире")
print("  2. Zoo (классификация животных)")
print("  3. Wine (регионы вин)")

dataset_choice = int(input("Ваш выбор (1-3): "))
X_scaled, y_true, dataset_name, has_labels = load_and_prepare_data(dataset_choice)

# ============================================================
# 2. ОЦЕНКА ТЕНДЕНЦИИ К КЛАСТЕРИЗАЦИИ
# ============================================================

print("\n[2] ОЦЕНКА ТЕНДЕНЦИИ К КЛАСТЕРИЗАЦИИ")
print("-" * 50)

def hopkins_statistic(X, sample_ratio=0.1):
    """
    Расчет коэффициента Хопкинса
    Значения: <0.5 - нет кластеризации, >0.75 - хорошая кластеризация
    """
    n_samples = X.shape[0]
    n_sample_points = int(n_samples * sample_ratio)
    
    # Случайные точки из исходного распределения
    sample_indices = np.random.choice(n_samples, n_sample_points, replace=False)
    real_points = X[sample_indices]
    
    # Случайные точки из равномерного распределения
    min_vals = X.min(axis=0)
    max_vals = X.max(axis=0)
    uniform_points = np.array([uniform.rvs(loc=min_vals[i], scale=max_vals[i]-min_vals[i], 
                                            size=n_sample_points) for i in range(X.shape[1])]).T
    
    # Расстояния до ближайших соседей
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2)
    nn.fit(X)
    
    # Для реальных точек
    u_distances = []
    for point in real_points:
        distances, _ = nn.kneighbors(point.reshape(1, -1))
        u_distances.append(distances[0][1])  # расстояние до 2-го соседа (исключая себя)
    
    # Для случайных точек
    w_distances = []
    for point in uniform_points:
        distances, _ = nn.kneighbors(point.reshape(1, -1))
        w_distances.append(distances[0][0])
    
    H = np.sum(w_distances) / (np.sum(u_distances) + np.sum(w_distances))
    return H

hopkins_score = hopkins_statistic(X_scaled.values)
print(f"\n  • Коэффициент Хопкинса: {hopkins_score:.4f}")
if hopkins_score > 0.75:
    print("    → Данные имеют сильную тенденцию к кластеризации (H > 0.75)")
elif hopkins_score > 0.5:
    print("    → Данные имеют умеренную тенденцию к кластеризации (0.5 < H < 0.75)")
else:
    print("    → Данные не имеют выраженной кластеризации (H < 0.5)")

# Gap Statistics
def gap_statistic(X, max_clusters=10, n_refs=5):
    """Расчет Gap Statistics для определения оптимального числа кластеров"""
    from sklearn.cluster import KMeans
    
    # Оригинальные дисперсии
    original_inertias = []
    for k in range(1, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        original_inertias.append(kmeans.inertia_)
    
    # Ссылочные дисперсии (случайные данные)
    ref_inertias = np.zeros((n_refs, max_clusters))
    for i in range(n_refs):
        # Генерация случайных данных в том же диапазоне
        random_data = np.random.uniform(low=X.min(axis=0), high=X.max(axis=0), size=X.shape)
        for k in range(1, max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(random_data)
            ref_inertias[i, k-1] = kmeans.inertia_
    
    # Gap statistic
    log_ref_inertias = np.log(ref_inertias)
    log_original_inertias = np.log(original_inertias)
    gaps = log_ref_inertias.mean(axis=0) - log_original_inertias
    
    # Стандартное отклонение
    sdk = np.sqrt(((log_ref_inertias - log_ref_inertias.mean(axis=0))**2).sum(axis=0) / n_refs)
    sk = sdk * np.sqrt(1 + 1/n_refs)
    
    optimal_k = np.argmax(gaps[1:] > gaps[:-1] - sk[1:]) + 2 if len(gaps) > 2 else 2
    
    return gaps, sk, optimal_k

gaps, sk, optimal_k_gap = gap_statistic(X_scaled.values, max_clusters=10)
print(f"\n  • Gap Statistics оптимальное k: {optimal_k_gap}")

# ============================================================
# 3. K-MEANS: ПОИСК ОПТИМАЛЬНОГО КОЛИЧЕСТВА КЛАСТЕРОВ
# ============================================================

print("\n[3] K-MEANS: ОПТИМИЗАЦИЯ КОЛИЧЕСТВА КЛАСТЕРОВ")
print("-" * 50)

max_clusters = min(10, X_scaled.shape[0] - 1)
inertias = []
silhouette_scores = []
dbi_scores = []

for k in range(2, max_clusters + 1):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels))
    dbi_scores.append(davies_bouldin_score(X_scaled, labels))

# Elbow method
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
k_range = range(2, max_clusters + 1)

axes[0, 0].plot(k_range, inertias, 'bo-')
axes[0, 0].set_xlabel('Количество кластеров (k)')
axes[0, 0].set_ylabel('Инерция')
axes[0, 0].set_title('Метод локтя (Elbow Method)')
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(k_range, silhouette_scores, 'ro-')
axes[0, 1].set_xlabel('Количество кластеров (k)')
axes[0, 1].set_ylabel('Silhouette Score')
axes[0, 1].set_title('Коэффициент силуэта')
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(k_range, dbi_scores, 'go-')
axes[1, 0].set_xlabel('Количество кластеров (k)')
axes[1, 0].set_ylabel('Davies-Bouldin Index')
axes[1, 0].set_title('Индекс Дэвиса-Болдина (меньше = лучше)')
axes[1, 0].grid(True, alpha=0.3)

# Оптимальные k по разным метрикам
optimal_k_elbow = k_range[np.argmax(np.diff(inertias, 2) < 0) + 1] if len(inertias) > 2 else 2
optimal_k_silhouette = k_range[np.argmax(silhouette_scores)]
optimal_k_dbi = k_range[np.argmin(dbi_scores)]

axes[1, 1].axis('off')
axes[1, 1].text(0.1, 0.5, f"""
Оптимальное количество кластеров:
  • Elbow Method: {optimal_k_elbow}
  • Silhouette Score: {optimal_k_silhouette}
  • Davies-Bouldin: {optimal_k_dbi}
  • Gap Statistics: {optimal_k_gap}
Рекомендуемое k: {optimal_k_silhouette}
""", fontsize=12, verticalalignment='center', transform=axes[1, 1].transAxes)

plt.suptitle(f'Анализ оптимального числа кластеров (K-means) - {dataset_name}', fontsize=14)
plt.tight_layout()
plt.savefig('clustering_results/01_optimal_clusters_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  • График сохранён: clustering_results/01_optimal_clusters_analysis.png")

# ============================================================
# 4. СРАВНЕНИЕ АЛГОРИТМОВ КЛАСТЕРИЗАЦИИ
# ============================================================

print("\n[4] СРАВНЕНИЕ АЛГОРИТМОВ КЛАСТЕРИЗАЦИИ")
print("-" * 50)

optimal_k = optimal_k_silhouette

# K-means
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

# DBSCAN (автоматический подбор eps)
from sklearn.neighbors import NearestNeighbors

# Защита от слишком маленького eps
n_neighbors = min(5, X_scaled.shape[0] - 1)
if n_neighbors < 1:
    n_neighbors = 1

nn = NearestNeighbors(n_neighbors=n_neighbors)
nn.fit(X_scaled)
distances, _ = nn.kneighbors(X_scaled)
distances = np.sort(distances[:, -1])

# Выбираем eps не меньше минимального расстояния
min_eps = distances[1] if len(distances) > 1 else 0.1
eps_optimal = max(distances[min(20, len(distances)-1)], min_eps, 0.1)

# Дополнительная корректировка для Zoo датасета
if dataset_choice == 2:  # Zoo dataset
    eps_optimal = max(eps_optimal, 0.5)  # Минимальный eps для Zoo

print(f"  DBSCAN параметры: eps={eps_optimal:.3f}, min_samples=3")

dbscan = DBSCAN(eps=eps_optimal, min_samples=3)
dbscan_labels = dbscan.fit_predict(X_scaled)

# Agglomerative Clustering
agglo = AgglomerativeClustering(n_clusters=optimal_k, linkage='ward')
agglo_labels = agglo.fit_predict(X_scaled)

# Сбор метрик
results = []
algorithms = ['K-means', 'DBSCAN', 'Agglomerative']

for name, labels in zip(algorithms, [kmeans_labels, dbscan_labels, agglo_labels]):
    n_clusters_found = len(np.unique(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1) if -1 in labels else 0
    
    metrics = {}
    
    # Silhouette Score (только если >1 кластер и нет шума)
    if n_clusters_found >= 2 and n_noise < len(labels) * 0.5:
        mask = labels != -1
        if mask.sum() > 0:
            metrics['silhouette'] = silhouette_score(X_scaled[mask], labels[mask])
        else:
            metrics['silhouette'] = -1
    else:
        metrics['silhouette'] = -1
    
    # Davies-Bouldin
    if n_clusters_found >= 2:
        try:
            metrics['davies_bouldin'] = davies_bouldin_score(X_scaled, labels)
        except:
            metrics['davies_bouldin'] = -1
    else:
        metrics['davies_bouldin'] = -1
    
    # Внешние метрики (если есть истинные метки)
    if has_labels:
        metrics['rand_index'] = adjusted_rand_score(y_true, labels)
        metrics['homogeneity'] = homogeneity_score(y_true, labels)
        metrics['completeness'] = completeness_score(y_true, labels)
        metrics['v_measure'] = v_measure_score(y_true, labels)
    
    results.append({
        'Алгоритм': name,
        'Кластеров': n_clusters_found,
        'Шума': n_noise,
        'Silhouette': metrics.get('silhouette', -1),
        'Davies-Bouldin': metrics.get('davies_bouldin', -1),
        'Rand Index': metrics.get('rand_index', -1),
        'V-measure': metrics.get('v_measure', -1)
    })

results_df = pd.DataFrame(results)
print("\nСравнение алгоритмов кластеризации:")
print(results_df.to_string(index=False))

# ============================================================
# 5. ВИЗУАЛИЗАЦИЯ КЛАСТЕРОВ (PCA + t-SNE)
# ============================================================

print("\n[5] ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("-" * 50)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
explained_var = pca.explained_variance_ratio_

# t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, X_scaled.shape[0]-1))
X_tsne = tsne.fit_transform(X_scaled)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# PCA визуализации
algorithms_labels = [kmeans_labels, dbscan_labels, agglo_labels]
titles = ['K-means', 'DBSCAN', 'Agglomerative']
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22']

for idx, (labels, title) in enumerate(zip(algorithms_labels, titles)):
    scatter = axes[0, idx].scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', alpha=0.7)
    axes[0, idx].set_xlabel(f'PC1 ({explained_var[0]:.1%})')
    axes[0, idx].set_ylabel(f'PC2 ({explained_var[1]:.1%})')
    axes[0, idx].set_title(f'{title} (PCA)')
    axes[0, idx].grid(True, alpha=0.3)

# t-SNE визуализации
for idx, (labels, title) in enumerate(zip(algorithms_labels, titles)):
    scatter = axes[1, idx].scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels, cmap='tab10', alpha=0.7)
    axes[1, idx].set_xlabel('t-SNE 1')
    axes[1, idx].set_ylabel('t-SNE 2')
    axes[1, idx].set_title(f'{title} (t-SNE)')
    axes[1, idx].grid(True, alpha=0.3)

plt.suptitle(f'Визуализация кластеров - {dataset_name}', fontsize=14)
plt.tight_layout()
plt.savefig('clustering_results/02_clusters_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("  • Визуализация кластеров: clustering_results/02_clusters_visualization.png")

# ============================================================
# 6. ДЕНДРОГРАММА ДЛЯ АГГЛОМЕРАТИВНОЙ КЛАСТЕРИЗАЦИИ
# ============================================================

print("\n[6] ДЕНДРОГРАММА")
print("-" * 50)

plt.figure(figsize=(14, 7))
# Ограничиваем количество образцов для читаемости
n_samples_dendro = min(50, X_scaled.shape[0])
linkage_matrix = linkage(X_scaled[:n_samples_dendro], method='ward')
dendrogram(linkage_matrix, truncate_mode='lastp', p=min(12, n_samples_dendro))
plt.title(f'Дендрограмма (Agglomerative Clustering) - {dataset_name}')
plt.xlabel('Индексы образцов')
plt.ylabel('Расстояние')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('clustering_results/03_dendrogram.png', dpi=150, bbox_inches='tight')
plt.close()
print("  • Дендрограмма: clustering_results/03_dendrogram.png")

# ============================================================
# 7. АНАЛИЗ ХАРАКТЕРИСТИК КЛАСТЕРОВ
# ============================================================

print("\n[7] АНАЛИЗ ХАРАКТЕРИСТИК КЛАСТЕРОВ (K-means)")
print("-" * 50)

# Создаем DataFrame с признаками и метками кластеров
X_analysis = X_scaled.copy()
X_analysis['Cluster'] = kmeans_labels

# Статистика по кластерам
cluster_stats = X_analysis.groupby('Cluster').agg(['mean', 'std', 'count'])
cluster_counts = X_analysis['Cluster'].value_counts().sort_index()

print("\nРазмеры кластеров:")
for cluster in sorted(X_analysis['Cluster'].unique()):
    print(f"  Кластер {cluster}: {cluster_counts[cluster]} образцов ({cluster_counts[cluster]/len(X_analysis)*100:.1f}%)")

# Топ-5 наиболее важных признаков для каждого кластера
print("\nХарактеристики кластеров (средние значения признаков в стандартизованном виде):")
for cluster in sorted(X_analysis['Cluster'].unique()):
    cluster_data = X_analysis[X_analysis['Cluster'] == cluster]
    means = cluster_data.drop(columns=['Cluster']).mean().sort_values(ascending=False)
    print(f"\n  Кластер {cluster} (n={cluster_counts[cluster]}):")
    print(f"    Наиболее высокие значения: {', '.join([f'{col}: {val:.2f}' for col, val in means.head(3).items()])}")
    print(f"    Наиболее низкие значения: {', '.join([f'{col}: {val:.2f}' for col, val in means.tail(3).items()])}")

# ============================================================
# 8. ТЕПЛОВАЯ КАРТА РАССТОЯНИЙ МЕЖДУ КЛАСТЕРАМИ
# ============================================================

# Вычисление центров кластеров
centroids = kmeans.cluster_centers_
cluster_distances = np.zeros((optimal_k, optimal_k))
for i in range(optimal_k):
    for j in range(optimal_k):
        cluster_distances[i, j] = np.linalg.norm(centroids[i] - centroids[j])

plt.figure(figsize=(10, 8))
sns.heatmap(cluster_distances, annot=True, fmt='.2f', cmap='YlOrRd', 
            xticklabels=[f'Cluster {i}' for i in range(optimal_k)],
            yticklabels=[f'Cluster {i}' for i in range(optimal_k)])
plt.title(f'Евклидовы расстояния между центрами кластеров - {dataset_name}')
plt.tight_layout()
plt.savefig('clustering_results/04_cluster_distances.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  • Тепловая карта расстояний: clustering_results/04_cluster_distances.png")

# ============================================================
# 9. ИТОГОВЫЕ ВЫВОДЫ
# ============================================================

print("\n" + "=" * 80)
print("ИТОГОВЫЕ ВЫВОДЫ")
print("=" * 80)

print(f"\nАнализ тенденции к кластеризации:")
print(f"  • Коэффициент Хопкинса: {hopkins_score:.4f}")
if hopkins_score > 0.75:
    print("    → Данные хорошо подходят для кластеризации")

print(f"\nЛучший алгоритм кластеризации:")
best_row = results_df.loc[results_df['Silhouette'].idxmax()] if results_df['Silhouette'].max() > 0 else results_df.iloc[0]
print(f"  • {best_row['Алгоритм']}:")
print(f"    - Silhouette Score: {best_row['Silhouette']:.4f}")
print(f"    - Davies-Bouldin: {best_row['Davies-Bouldin']:.4f}")

if has_labels:
    best_external = results_df.loc[results_df['Rand Index'].idxmax()]
    print(f"\nСравнение с истинными метками:")
    print(f"  • Лучший Rand Index: {best_external['Алгоритм']} ({best_external['Rand Index']:.4f})")
    print(f"  • Лучший V-measure: {results_df.loc[results_df['V-measure'].idxmax(), 'Алгоритм']} ({results_df['V-measure'].max():.4f})")

print(f"\nХарактеристики кластеров (K-means, k={optimal_k}):")
for cluster in sorted(X_analysis['Cluster'].unique()):
    print(f"  • Кластер {cluster}: {cluster_counts[cluster]} образцов")

print(f"\nВсе результаты сохранены в папке 'clustering_results/'")
print("=" * 80)

# Сохранение результатов в CSV
results_df.to_csv('clustering_results/clustering_comparison.csv', index=False)
X_analysis.to_csv('clustering_results/clustered_data.csv', index=False)
print("\n  • Результаты сохранены в CSV файлы")