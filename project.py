import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


DATA_PATH = "boardgame-geek-dataset_organized.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 160)


def save_plot(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# 데이터 로드

df_raw = pd.read_csv(DATA_PATH)

print("Shape:", df_raw.shape)
print("\nColumns:")
print(df_raw.columns.tolist())

use_cols = [
    "boardgame",
    "avg_rating", "num_ratings", "rank_overall",
    "complexity", "max_playtime", "min_players", "max_players",
    "minimum_age", "release_year"
]
df = df_raw[use_cols].copy()

# 전처리
num_cols = [
    "avg_rating", "num_ratings", "rank_overall",
    "complexity", "max_playtime", "min_players", "max_players",
    "minimum_age", "release_year"
]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=["boardgame"] + num_cols).copy()

df = df[
    (df["max_playtime"] > 0) &
    (df["release_year"] > 0) &
    (df["minimum_age"] >= 1) &
    (df["min_players"] >= 1) & (df["max_players"] >= 1) &
    (df["min_players"] <= df["max_players"]) &
    (df["complexity"] > 0) & (df["complexity"] <= 5) &
    (df["rank_overall"] >= 1)
].copy()

print("\nAfter preprocessing shape:", df.shape)


# 클러스터링용 특징(숫자형만)
features = ["complexity", "max_playtime", "min_players", "max_players", "minimum_age", "release_year"]
X = df[features].astype(float).copy()

# 스케일링
scaler = StandardScaler()
X_s = scaler.fit_transform(X)


# k 선택 (silhouette)
k_candidates = [3, 4, 5, 6, 7, 8, 9, 10]
sil_scores = {}

best_k = None
best_sil = -1

for k in k_candidates:
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = km.fit_predict(X_s)
    sil = silhouette_score(X_s, labels)
    sil_scores[k] = sil

    if sil > best_sil:
        best_sil = sil
        best_k = k

# 그래프 1 silhouette vs k
plt.figure(figsize=(8, 4))
ks = list(sil_scores.keys())
ss = [sil_scores[k] for k in ks]
plt.plot(ks, ss, marker="o")
plt.title("Silhouette Score by k")
plt.xlabel("k (number of clusters)")
plt.ylabel("silhouette score")
save_plot(os.path.join(OUT_DIR, "plot_silhouette_by_k.png"))

# 최적 k로 최종 KMeans
final_km = KMeans(n_clusters=best_k, random_state=42, n_init="auto")
df["cluster"] = final_km.fit_predict(X_s)

cluster_sizes = df["cluster"].value_counts().sort_index()

# 그래프 2 cluster sizes
plt.figure(figsize=(8, 4))
cluster_sizes.plot(kind="bar")
plt.title(f"Cluster Sizes (k={best_k})")
plt.xlabel("cluster")
plt.ylabel("count")
plt.xticks(rotation=0, ha="center")
save_plot(os.path.join(OUT_DIR, "plot_cluster_sizes.png"))


# 콘솔 출력: 클러스터별 요약
print("\nDone.")
print(f"- Best k = {best_k} (silhouette={best_sil:.4f})")
print(f"- Saved graphs to: {OUT_DIR}/")
print("  * plot_silhouette_by_k.png")
print("  * plot_cluster_sizes.png")

print("\n[Cluster sizes]")
print(cluster_sizes.to_string())

# 요약 통계
summary_cols = [
    "avg_rating", "num_ratings", "rank_overall",
    "complexity", "max_playtime", "min_players", "max_players",
    "minimum_age", "release_year"
]

cluster_summary = (
    df.groupby("cluster")[summary_cols]
      .agg(["mean", "median", "count"])
)

# 보기 좋게 소수점 정리
cluster_summary_rounded = cluster_summary.copy()
for col in cluster_summary_rounded.columns:
    if col[1] in ("mean", "median"):
        cluster_summary_rounded[col] = cluster_summary_rounded[col].round(3)

print("\n[Cluster summary: mean / median / count]")
print(cluster_summary_rounded)

# 각 클러스터 대표 게임 일부 출력
print("\n[Example games per cluster (top 3 by best rank_overall)]")
for c in cluster_sizes.index:
    sub = df[df["cluster"] == c].sort_values("rank_overall").head(3)
    titles = sub[["boardgame", "rank_overall", "avg_rating", "num_ratings", "complexity", "max_playtime"]]
    print(f"\n- cluster {c}:")
    print(titles.to_string(index=False))
