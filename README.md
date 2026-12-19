# Customer Segmentation (Segmentation des clients) — Complete Study Guide

**Course:** Machine Learning approfondi — Bachelor IAScid, École Supérieure de Technologie, Université Moulay Ismail (2026–2027)
**Scope:** Mini-project **No. 2 only** — *Segmentation des clients*

> **How to read this guide.** The original PDF is short: it gives a project specification, not a lesson. Everything it states explicitly is marked **📄 [From the document]**. Everything else (theory, formulas, code, examples, advice) was added to help you learn from zero and is marked **💡 [Added explanation]**. No dataset is named in the PDF, so any dataset mentioned below is only a suggestion.

---

## Table of Contents

1. [What the document says about Project 2](#1-what-the-document-says-about-project-2)
2. [Introduction: what is customer segmentation?](#2-introduction-what-is-customer-segmentation)
3. [Machine learning background: supervised vs. unsupervised](#3-machine-learning-background-supervised-vs-unsupervised)
4. [Step 1 — Understanding the problem](#4-step-1--understanding-the-problem)
5. [Step 2 — Data exploration](#5-step-2--data-exploration)
6. [Step 3 — Preprocessing (including standardization)](#6-step-3--preprocessing-including-standardization)
7. [PCA: Principal Component Analysis](#7-pca-principal-component-analysis)
8. [Step 4 — Modeling: three clustering algorithms](#8-step-4--modeling-three-clustering-algorithms)
   - 8.1 K-Means
   - 8.2 Hierarchical clustering
   - 8.3 DBSCAN
9. [Step 5 — Optimization of hyperparameters](#9-step-5--optimization-of-hyperparameters)
10. [Step 6 — Evaluation: Elbow, Silhouette, ARI](#10-step-6--evaluation-elbow-silhouette-ari)
11. [Step 7 — Comparing models and choosing the best](#11-step-7--comparing-models-and-choosing-the-best)
12. [Step 8 — Interpretation and limits](#12-step-8--interpretation-and-limits)
13. [Complete end-to-end code template](#13-complete-end-to-end-code-template)
14. [Deliverables and report plan](#14-deliverables-and-report-plan)
15. [Common mistakes](#15-common-mistakes)
16. [Self-test questions](#16-self-test-questions)
17. [Final summary](#17-final-summary)

---

## 1. What the document says about Project 2

### 📄 [From the document] — Project description

| Item | Content |
|---|---|
| Project number | 2 |
| Title | Segmentation des clients (Customer segmentation) |
| Algorithms | **K-Means**, **hierarchical clustering** (clustering hiérarchique), **DBSCAN** |
| Techniques | **Standardization** (standardisation), **PCA** |
| Evaluation | **Elbow**, **Silhouette**, **ARI** *if the real labels are available* |

### 📄 [From the document] — General requirements (apply to every group)

Each group must carry out these eight steps:

1. **Compréhension du problème** — present the problem and the objectives.
2. **Exploration des données** — descriptive statistics, visualizations, analysis of the variables.
3. **Prétraitement** — missing values, outliers, encoding, standardization if needed.
4. **Modélisation** — apply **at least three different algorithms**.
5. **Optimisation** — use `GridSearchCV` or `RandomizedSearchCV` to optimize hyperparameters.
6. **Évaluation** — use metrics suited to the problem.
7. **Comparaison** — compare the models and justify the choice of the best one.
8. **Interprétation** — analyze the results and the limits of the model.

### 📄 [From the document] — Deliverables

- A well-commented **Python notebook**.
- A **scientific report of 8 to 12 pages**.
- An **oral presentation of 10 to 15 minutes**.
- A **demonstration of the results and their interpretation**.<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1920 1080\" width=\"1920\" height=\"1080\"><rect width=\"1920\" height=\"1080\" fill=\"#cfe8ff\"/><rect y=\"800\" width=\"1920\" height=\"280\" fill=\"#b08968\"/><rect x=\"1300\" y=\"150\" width=\"400\" height=\"300\" fill=\"#9ad1ff\" stroke=\"#6b4f3a\" stroke-width=\"12\"/><rect x=\"200\" y=\"250\" width=\"300\" height=\"500\" fill=\"#e9c46a\"/><g transform=\"translate(640,700)\"><rect x=\"-60\" y=\"0\" width=\"120\" height=\"200\" rx=\"40\" fill=\"#f4a261\"/><circle cx=\"0\" cy=\"-20\" r=\"70\" fill=\"#ffe0bd\"/><circle cx=\"-25\" cy=\"-30\" r=\"8\" fill=\"#222\"/><circle cx=\"25\" cy=\"-30\" r=\"8\" fill=\"#222\"/><path d=\"M-30 5 Q0 30 30 5\" stroke=\"#222\" stroke-width=\"6\" fill=\"none\"/><text y=\"260\" font-size=\"40\" text-anchor=\"middle\" fill=\"#fff\" font-family=\"Arial\">Chef Benny</text></g><g transform=\"translate(1280,700)\"><rect x=\"-60\" y=\"0\" width=\"120\" height=\"200\" rx=\"40\" fill=\"#2a9d8f\"/><circle cx=\"0\" cy=\"-20\" r=\"70\" fill=\"#ffe0bd\"/><circle cx=\"-25\" cy=\"-30\" r=\"8\" fill=\"#222\"/><circle cx=\"25\" cy=\"-30\" r=\"8\" fill=\"#222\"/><path d=\"M-30 5 Q0 30 30 5\" stroke=\"#222\" stroke-width=\"6\" fill=\"none\"/><text y=\"260\" font-size=\"40\" text-anchor=\"middle\" fill=\"#fff\" font-family=\"Arial\">Bubbles</text></g></svg>

### 💡 [Added explanation] — A point you should notice early

The general specification mentions `GridSearchCV` / `RandomizedSearchCV`. These tools are designed for **supervised** learning (they need a score computed against true labels). Clustering is **unsupervised**, so you need a small adaptation, explained in [Section 9](#9-step-5--optimization-of-hyperparameters). Understanding this shows the evaluator that you grasp the difference.

---

## 2. Introduction: what is customer segmentation?

### 💡 Definition

**Customer segmentation** means dividing a company's customers into **groups (segments)** so that:

- customers **inside the same group** are **similar** to one another (similar behavior, spending, age, etc.);
- customers **in different groups** are **different** from each other.

### 💡 Why does it matter? (the WHY)

A company cannot treat 100,000 customers as one identical mass. With segments, it can:

| Business goal | Example |
|---|---|
| Targeted marketing | Send a luxury-product offer only to high-spending customers |
| Customer retention | Detect a group of customers that buys less and less, and send them a discount |
| Product recommendation | Suggest products popular in the customer's segment |
| Resource allocation | Spend more of the advertising budget on the most profitable segment |
| Pricing | Adapt promotions to each segment's price sensitivity |

### 💡 Simple example

A shop has 200 customers described by **annual income** and **spending score**. After segmentation you might find:

- Segment A: high income, high spending → *"premium customers"*
- Segment B: high income, low spending → *"potential customers to convince"*
- Segment C: low income, high spending → *"enthusiastic but budget-limited"*
- Segment D: low income, low spending → *"low-priority customers"*

> These names are **not given by the algorithm**. The algorithm only outputs group numbers (0, 1, 2, …). **You** interpret them (Step 8).

---

## 3. Machine learning background: supervised vs. unsupervised

### 💡 Supervised learning
You have inputs **X** and a known answer **y** (the label). The model learns to predict *y*. Example: predicting diabetes (Project 1 of your document).

### 💡 Unsupervised learning
You only have **X**. There is **no correct answer** given. The model searches for hidden structure. **Clustering** is the main unsupervised task: grouping similar data points together.

```mermaid
flowchart TD
    ML[Machine Learning] --> S[Supervised<br/>X and y known]
    ML --> U[Unsupervised<br/>only X]
    S --> C1[Classification]
    S --> R1[Regression]
    U --> CL[Clustering ← Project 2]
    U --> DR[Dimension reduction ← PCA]
```

### 💡 Consequence for evaluation

Without true labels you cannot compute "accuracy". You must use **internal metrics** (Elbow/inertia, Silhouette) that judge the clusters only from the data geometry. If true labels happen to exist, you can also use an **external metric** (ARI). This is exactly why the document lists "ARI **si les étiquettes réelles sont disponibles**" (if real labels are available).

### 💡 Key idea: distance
Almost all clustering relies on **distance** between points. The most common is the **Euclidean distance**:

$$
d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{j=1}^{p} (x_j - y_j)^2}
$$

- $\mathbf{x}, \mathbf{y}$: two customers (each is a vector of $p$ features)
- $x_j$: the value of feature $j$ for customer $\mathbf{x}$
- $p$: the number of features

This is why **standardization** is critical (see Section 6): if one feature (income, in thousands) is much bigger than another (age, in tens), it will dominate the distance.

---

## 4. Step 1 — Understanding the problem

### 📄 [From the document]
Present the problem (*problématique*) and the objectives.

### 💡 What to write
1. **Business context:** who is the company, what are its customers?
2. **Problem statement:** "How can we group customers into homogeneous segments from their characteristics?"
3. **Objectives:** e.g.
   - discover natural groups of customers,
   - compare three clustering algorithms,
   - choose the best one with objective metrics,
   - give actionable business interpretations.
4. **Type of task:** unsupervised learning (clustering).
5. **Data description:** source, number of customers, features.

### 💡 Dataset ideas (suggestions only — not in the PDF)
- *Mall Customers* dataset (age, gender, annual income, spending score): small, good for visualization.
- *Online Retail* transactions turned into **RFM** features (Recency, Frequency, Monetary): realistic business case.

Check with your instructor which dataset is expected.

---

## 5. Step 2 — Data exploration

### 📄 [From the document]
Descriptive statistics, visualizations, and analysis of the variables.

### 💡 Why explore first?
Because clustering is sensitive to the data's scale, distribution, outliers and correlations. You need to *see* the data before modeling.

### 💡 What to do and how

**a) Basic inspection**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("customers.csv")

print(df.shape)        # (rows, columns)
print(df.head())       # first 5 rows
df.info()              # types and non-null counts
print(df.describe())   # count, mean, std, min, quartiles, max
print(df.isna().sum()) # missing values per column
```
- `describe()` gives the **descriptive statistics**: mean, standard deviation (spread), min/max, 25%/50%/75% quantiles.

**b) Distributions** (one variable at a time)
```python
num_cols = df.select_dtypes(include="number").columns
df[num_cols].hist(bins=20, figsize=(12, 8))
plt.show()
```
Look for skewness (long tail to one side) and unusual values.

**c) Outliers** with boxplots
```python
for c in num_cols:
    sns.boxplot(x=df[c]); plt.title(c); plt.show()
```

**d) Relationships between variables**
```python
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
sns.pairplot(df[num_cols])
```
- The **correlation** $r \in [-1, 1]$ measures a linear relationship. Highly correlated features carry redundant information (a reason to use PCA).

**e) Categorical variables**
```python
sns.countplot(x="Gender", data=df)
```

### 💡 Important notes
- Write down **what you observe** (e.g. "income is right-skewed", "two features are strongly correlated"). Evaluators value interpretation, not just plots.
- Exploration is where you can already guess how many groups might exist.

---

## 6. Step 3 — Preprocessing

### 📄 [From the document]
Missing values, outliers, encoding, and standardization if necessary. The Project 2 description also lists **standardization** as a technique.

### 6.1 Missing values (valeurs manquantes)

**Definition:** cells with no value (`NaN`).

**Strategies:**
| Situation | Strategy |
|---|---|
| Very few missing rows | Drop them: `df.dropna()` |
| Numeric column | Fill with median (robust) or mean |
| Categorical column | Fill with the mode (most frequent value) |

```python
from sklearn.impute import SimpleImputer
imp = SimpleImputer(strategy="median")
df[num_cols] = imp.fit_transform(df[num_cols])
```

### 6.2 Outliers (valeurs aberrantes)

**Definition:** values very far from the rest.

**Why it matters for clustering:**
- K-Means uses means → outliers drag the centers.
- Hierarchical (Ward / complete linkage) can be distorted.
- DBSCAN actually **detects** outliers as *noise*, which is a strength.

**IQR rule** (a standard detection method):

$$
\text{lower} = Q_1 - 1.5 \times IQR, \qquad \text{upper} = Q_3 + 1.5 \times IQR, \qquad IQR = Q_3 - Q_1
$$

- $Q_1$: 25th percentile; $Q_3$: 75th percentile.
- Any value outside $[\text{lower}, \text{upper}]$ is flagged.

```python
def iqr_bounds(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5*iqr, q3 + 1.5*iqr

for c in num_cols:
    lo, hi = iqr_bounds(df[c])
    print(c, ((df[c] < lo) | (df[c] > hi)).sum(), "outliers")
```
**Options:** remove them, cap them (*winsorizing*), apply a log transform, or keep them (and justify, especially if using DBSCAN). **Never delete data without explaining why** — an "outlier" customer may be your most valuable one.

### 6.3 Encoding (encodage)

Algorithms need numbers, not text. Convert categorical variables:

- **Binary** (Male/Female) → 0/1.
- **Nominal with several categories** (city) → **One-Hot Encoding** (one 0/1 column per category). Avoid label numbers (1,2,3) for non-ordered categories, because the distance would imply a false order.

```python
df = pd.get_dummies(df, columns=["Gender"], drop_first=True)
```

### 6.4 Standardization (standardisation)

**Definition:** transform each feature to have **mean 0** and **standard deviation 1** (the *z-score*).

$$
z = \frac{x - \mu}{\sigma}
$$

- $x$: original value
- $\mu$: mean of the feature
- $\sigma$: standard deviation of the feature
- $z$: standardized value (how many standard deviations away from the mean)

**Why (the WHY):** Suppose customer A has income = 60 000 and age = 30, and customer B has income = 61 000 and age = 60. Raw distance ≈ $\sqrt{1000^2 + 30^2} \approx 1000.4$: the age difference is **invisible** because income has a much larger scale. After standardization both features weigh comparably.

```python
from sklearn.preprocessing import StandardScaler
X = df[["Age", "Annual_Income", "Spending_Score"]]
X_scaled = StandardScaler().fit_transform(X)
```

> ⚠️ **Common mistake:** forgetting to standardize before K-Means, hierarchical clustering, DBSCAN or PCA. All of them depend on distances/variances.
> Also, binary dummy columns usually don't need scaling, but be consistent and justify your choice.

---

## 7. PCA: Principal Component Analysis

### 📄 [From the document]
PCA is listed as a technique for Project 2.

### 💡 Introduction
When you have many features (10, 20, 50…), it's impossible to plot the data, and many features may be redundant. **PCA** (Analyse en Composantes Principales) is a **dimensionality reduction** method: it builds **new axes** (principal components) that summarize the data with as little loss of information as possible.

### 💡 Definition
A **principal component** is a new variable that is a **linear combination** of the original ones, chosen so that:
1. **PC1** points in the direction of **maximum variance** in the data.
2. **PC2** is **orthogonal** (perpendicular) to PC1 and captures the maximum of the remaining variance.
3. And so on for PC3, PC4…

Variance = amount of information (spread) in the data.

### 💡 How it works (step by step)
1. Standardize the data.
2. Compute the **covariance matrix** $\Sigma$ of the features.
3. Compute its **eigenvectors** (directions = components) and **eigenvalues** (variance captured along each direction).
4. Sort components by decreasing eigenvalue.
5. Keep the first $k$ components and project the data onto them.

Projection:
$$
Z = X_{\text{scaled}} \, W_k
$$
- $X_{\text{scaled}}$: $n \times p$ standardized data matrix
- $W_k$: $p \times k$ matrix whose columns are the first $k$ eigenvectors
- $Z$: $n \times k$ data in the new space

### 💡 Explained variance (variance expliquée)

$$
\text{ratio}_i = \frac{\lambda_i}{\sum_{j=1}^{p} \lambda_j}
$$
- $\lambda_i$: eigenvalue of component $i$ (variance along it)
- $\text{ratio}_i$: proportion of the total variance captured by component $i$

**Cumulative explained variance** = sum of the ratios of the first $k$ components. A common rule: keep enough components to reach **~80–95 %**.

```python
from sklearn.decomposition import PCA

pca = PCA()                      # keep all components first
X_pca_full = pca.fit_transform(X_scaled)

print(pca.explained_variance_ratio_)
print(np.cumsum(pca.explained_variance_ratio_))

plt.plot(np.cumsum(pca.explained_variance_ratio_), marker="o")
plt.xlabel("Number of components"); plt.ylabel("Cumulative explained variance")
plt.axhline(0.95, ls="--"); plt.show()

# Reduce to 2 components for visualization
pca2 = PCA(n_components=2)
X_2d = pca2.fit_transform(X_scaled)
```

### 💡 Two uses of PCA in this project
1. **Visualization:** project clusters to 2D (PC1 vs PC2) to see them on a scatter plot.
2. **Preprocessing before clustering:** reduce noise/redundancy, and reduce the "curse of dimensionality" (in high dimensions, all distances become similar, which hurts clustering).

### 💡 Important notes
- PCA is **linear** and sensitive to scale → always standardize first.
- Components are harder to interpret than original features; look at `pca.components_` (the *loadings*) to see which original features each component mixes.
- If you cluster **in** PCA space, say so clearly in the report, and compare with clustering on the original standardized space if possible.

---

## 8. Step 4 — Modeling: three clustering algorithms

### 📄 [From the document]
At least three different algorithms are required. For Project 2: **K-Means, hierarchical clustering, DBSCAN**.

```mermaid
flowchart LR
    A[Raw data] --> B[Preprocessing<br/>missing, outliers, encoding]
    B --> C[Standardization]
    C --> D{PCA optional}
    D --> E[K-Means]
    D --> F[Hierarchical]
    D --> G[DBSCAN]
    E --> H[Evaluation<br/>Elbow, Silhouette, ARI]
    F --> H
    G --> H
    H --> I[Comparison and interpretation]
```

---

### 8.1 K-Means

#### Introduction
The most popular clustering algorithm. You choose the number of clusters **K** in advance; the algorithm finds K **centroids** (cluster centers) and assigns each point to the nearest one.

#### Definitions
- **Centroid:** the mean point of a cluster.
- **Inertia (WCSS — Within-Cluster Sum of Squares):** total squared distance between each point and its cluster's centroid.

$$
J = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \lVert \mathbf{x}_i - \boldsymbol{\mu}_k \rVert^2
$$
- $K$: number of clusters
- $C_k$: set of points in cluster $k$
- $\boldsymbol{\mu}_k$: centroid of cluster $k$
- $J$: inertia — K-Means tries to **minimize** it.

#### How it works (algorithm)
1. Choose $K$.
2. Initialize $K$ centroids (randomly, or with **k-means++**, a smarter start that spreads them out).
3. **Assignment step:** assign each point to the nearest centroid.
4. **Update step:** recompute each centroid as the mean of its assigned points.
5. Repeat 3–4 until assignments no longer change (convergence) or `max_iter` is reached.

```mermaid
flowchart TD
    A[Choose K] --> B[Initialize K centroids]
    B --> C[Assign each point to nearest centroid]
    C --> D[Recompute centroids as cluster means]
    D --> E{Assignments changed?}
    E -- yes --> C
    E -- no --> F[Done]
```

#### Simple example (1D)
Points: 1, 2, 3, 10, 11, 12 with K = 2, initial centroids 1 and 12.
- Assign: {1,2,3} → centroid 1 (nearest), {10,11,12} → centroid 12.
- Update: centroids become 2 and 11.
- Reassign: nothing changes → converged. Clusters: {1,2,3} and {10,11,12}.

#### Code
```python
from sklearn.cluster import KMeans

km = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
labels_km = km.fit_predict(X_scaled)

print(km.cluster_centers_)  # centroids (in standardized space)
print(km.inertia_)          # J
```
- `n_clusters`: K.
- `init="k-means++"`: smart initialization.
- `n_init=10`: run 10 times with different starts and keep the best (K-Means can fall into a bad local minimum).
- `random_state`: makes results reproducible.

#### Strengths and weaknesses
| ✅ Strengths | ❌ Weaknesses |
|---|---|
| Simple, fast, scales to large data | Must choose K beforehand |
| Easy to interpret (centroids) | Assumes roughly **round (spherical)** clusters of similar size |
| | Sensitive to outliers and scale |
| | Can't find arbitrary shapes |

#### Hyperparameters to tune
`n_clusters`, `init`, `n_init`, `max_iter`. The most important is **K** — chosen with Elbow and Silhouette (Section 10).

---

### 8.2 Hierarchical clustering (clustering hiérarchique)

#### Introduction
Instead of fixing K at the start, it builds a **tree of clusters** (a *dendrogram*). You then "cut" the tree at a chosen height to get the clusters.

#### Two approaches
- **Agglomerative (bottom-up)** — the standard: start with each point alone, repeatedly merge the two closest clusters until only one remains.
- **Divisive (top-down):** start with all points in one cluster and split. (Rarely used.)

#### Linkage: how to measure distance *between clusters*
| Linkage | Distance between clusters A and B | Behavior |
|---|---|---|
| **Single** | smallest distance between any pair of points | creates long "chains" |
| **Complete** | largest distance between any pair of points | compact clusters |
| **Average** | mean of all pairwise distances | compromise |
| **Ward** | merge that gives the **smallest increase of total within-cluster variance** | compact, similar-size clusters; most similar to K-Means; works with Euclidean distance |

Ward's criterion:
$$
\Delta(A,B) = \frac{|A|\,|B|}{|A|+|B|}\,\lVert \boldsymbol{\mu}_A - \boldsymbol{\mu}_B \rVert^2
$$
- $|A|, |B|$: sizes of clusters A and B
- $\boldsymbol{\mu}_A, \boldsymbol{\mu}_B$: their centroids
- $\Delta$: the increase of inertia caused by merging them; Ward merges the pair with the smallest $\Delta$.

#### How it works (agglomerative)
1. Each of the $n$ points is its own cluster.
2. Compute distances between all clusters (per the linkage).
3. Merge the two closest clusters.
4. Repeat until a single cluster remains.
5. Draw the **dendrogram**; cut it horizontally to get $K$ clusters.

#### Reading a dendrogram
- The **x-axis** shows data points (or merged groups).
- The **y-axis** is the **distance** at which merges happen.
- A **large vertical gap** (a long line without merges) suggests a natural place to cut → this indicates a good number of clusters.

#### Code
```python
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import AgglomerativeClustering

# Dendrogram
Z = linkage(X_scaled, method="ward")
plt.figure(figsize=(12, 5))
dendrogram(Z, truncate_mode="lastp", p=30)   # show last 30 merges
plt.title("Dendrogram (Ward)"); plt.ylabel("Distance"); plt.show()

# Cluster with a chosen K
agg = AgglomerativeClustering(n_clusters=4, linkage="ward")
labels_hc = agg.fit_predict(X_scaled)
```
- `linkage(...)` builds the merge tree.
- `truncate_mode="lastp", p=30` makes the plot readable for large data.
- `AgglomerativeClustering(linkage="ward")` returns flat labels. (Ward requires Euclidean distance.)

#### Strengths and weaknesses
| ✅ Strengths | ❌ Weaknesses |
|---|---|
| No need to fix K before running | Slow and memory-heavy on large data (about $O(n^2)$ memory) |
| Dendrogram gives a visual structure | Merges are **irreversible** (no correction of early mistakes) |
| Can reveal nested groups (sub-segments) | Sensitive to outliers and linkage choice |

#### Hyperparameters to tune
`n_clusters`, `linkage` (ward/complete/average/single), `metric` (distance; Ward needs Euclidean).

---

### 8.3 DBSCAN

#### Introduction
**DBSCAN** = *Density-Based Spatial Clustering of Applications with Noise*. It defines clusters as **dense regions** separated by sparse regions. It does **not** need K, can find **arbitrary shapes**, and explicitly labels **noise** (outliers).

#### Two hyperparameters
- **`eps` ($\varepsilon$):** radius of the neighborhood around a point.
- **`min_samples`:** minimum number of points (including the point itself in scikit-learn) required inside that radius to be considered dense.

#### Point types
| Type | Definition |
|---|---|
| **Core point** | has at least `min_samples` points within distance `eps` |
| **Border point** | not a core point, but lies within `eps` of a core point |
| **Noise point (outlier)** | neither core nor border → label **−1** |

#### How it works
1. Pick an unvisited point; find its `eps`-neighbors.
2. If it has ≥ `min_samples` neighbors → it's a core point: start a new cluster.
3. Expand: all neighbors join; if a neighbor is also core, add *its* neighbors too (chain reaction).
4. If not dense enough, mark it as noise (it might later become a border point of another cluster).
5. Continue until every point is visited.

```mermaid
flowchart TD
    A[Pick unvisited point] --> B{≥ min_samples<br/>within eps?}
    B -- yes --> C[Start cluster, expand through core neighbors]
    B -- no --> D[Mark noise, may later become border]
    C --> E[Next unvisited point]
    D --> E
```

#### Choosing `eps` with the k-distance graph
1. Set `min_samples` (rule of thumb: $\geq p + 1$, often $2p$, where $p$ is the number of features; commonly 4–10).
2. For each point compute the distance to its $k$-th nearest neighbor ($k$ = `min_samples`).
3. Sort and plot these distances. The **"knee"** (sudden rise) is a good `eps`.

```python
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

k = 5
nn = NearestNeighbors(n_neighbors=k).fit(X_scaled)
dist, _ = nn.kneighbors(X_scaled)
plt.plot(np.sort(dist[:, -1]))
plt.ylabel(f"{k}-th neighbor distance"); plt.show()

db = DBSCAN(eps=0.5, min_samples=5)
labels_db = db.fit_predict(X_scaled)

n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
n_noise = (labels_db == -1).sum()
print(n_clusters, "clusters,", n_noise, "noise points")
```

#### Strengths and weaknesses
| ✅ Strengths | ❌ Weaknesses |
|---|---|
| No need to choose K | Very sensitive to `eps` and `min_samples` |
| Finds non-spherical clusters | Struggles when clusters have **different densities** |
| Detects outliers automatically | Distances lose meaning in high dimensions |
| | May give one big cluster + noise, or all noise, if badly tuned |

> ⚠️ **Important when evaluating:** noise points have label −1. When computing Silhouette for DBSCAN, either exclude noise points or report how many were excluded; also require at least 2 clusters, otherwise Silhouette is undefined.

---

### 8.4 Quick comparison table

| Criterion | K-Means | Hierarchical | DBSCAN |
|---|---|---|---|
| Need to choose K? | Yes | Choose by cutting dendrogram | No |
| Cluster shape | Spherical | Depends on linkage | Arbitrary |
| Detects outliers | No | No | **Yes** (label −1) |
| Scalability | Excellent | Poor on large data | Good (with indexing) |
| Main hyperparameters | K | K / distance threshold, linkage | eps, min_samples |
| Deterministic? | No (random init) | Yes | Mostly yes |

---

## 9. Step 5 — Optimization of hyperparameters

### 📄 [From the document]
Use `GridSearchCV` or `RandomizedSearchCV` to optimize hyperparameters. *(This is in the general specification applied to all projects.)*

### 💡 What is a hyperparameter?
A setting you choose **before** training (e.g. K, `eps`, `linkage`), as opposed to *parameters* learned from data (e.g. centroid positions).

### 💡 Grid search vs. random search
- **Grid search:** tests **every combination** in a predefined grid. Exhaustive but expensive.
- **Randomized search:** tests a random sample of combinations. Faster for large spaces.

### 💡 The clustering adaptation (very important)
`GridSearchCV` normally needs a **scorer** comparing predictions with true labels *y*. In clustering there's no *y*. Two valid solutions:

**Option A — Use `GridSearchCV` with a custom unsupervised scorer** (Silhouette):
```python
from sklearn.model_selection import GridSearchCV
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def silhouette_scorer(estimator, X):
    labels = estimator.fit_predict(X)
    if len(set(labels)) < 2:
        return -1
    return silhouette_score(X, labels)

param_grid = {"n_clusters": range(2, 11),
              "init": ["k-means++", "random"],
              "n_init": [10, 20]}

gs = GridSearchCV(KMeans(random_state=42), param_grid,
                  scoring=silhouette_scorer,
                  cv=[(np.arange(len(X_scaled)), np.arange(len(X_scaled)))])
# The trick: a single "split" using all data both for fit and score,
# because clustering has no train/test notion in the classical sense.
gs.fit(X_scaled)
print(gs.best_params_, gs.best_score_)
```

**Option B — Manual loop (simple and transparent)**, especially for DBSCAN, where noise needs special handling:
```python
from itertools import product
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

results = []
for eps, ms in product([0.3, 0.4, 0.5, 0.6, 0.8], [3, 5, 8, 10]):
    lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_scaled)
    mask = lab != -1
    n_cl = len(set(lab[mask]))
    if n_cl >= 2:
        sc = silhouette_score(X_scaled[mask], lab[mask])
        results.append((eps, ms, n_cl, (~mask).sum(), sc))

res = pd.DataFrame(results, columns=["eps","min_samples","clusters","noise","silhouette"])
print(res.sort_values("silhouette", ascending=False).head())
```
> The grid approach (Option A) is a custom adaptation I propose; the PDF only names the tools. Be ready to explain this choice in your oral defense.

### 💡 Hyperparameters to search

| Algorithm | Hyperparameters |
|---|---|
| K-Means | `n_clusters`, `init`, `n_init` |
| Hierarchical | `n_clusters`, `linkage`, `metric` |
| DBSCAN | `eps`, `min_samples` |
| PCA (optional) | `n_components` |

### 💡 Caution
Do not select hyperparameters **only** by maximizing Silhouette without checking business meaning: a 2-cluster solution often has a high Silhouette but is useless for marketing.

---

## 10. Step 6 — Evaluation: Elbow, Silhouette, ARI

### 📄 [From the document]
For Project 2: **Elbow**, **Silhouette**, and **ARI if real labels are available**.

### 10.1 Elbow method (méthode du coude)

**Idea:** run K-Means for K = 1, 2, 3, … and plot the inertia $J$. Inertia always decreases as K grows (more clusters = smaller distances). The "elbow" is the K after which the decrease becomes slow — adding more clusters brings little gain.

```python
inertias = []
Ks = range(1, 11)
for k in Ks:
    inertias.append(KMeans(n_clusters=k, n_init=10, random_state=42)
                    .fit(X_scaled).inertia_)

plt.plot(Ks, inertias, marker="o")
plt.xlabel("K"); plt.ylabel("Inertia (WCSS)"); plt.title("Elbow method")
plt.show()
```

**Limit:** the elbow is often ambiguous (a smooth curve). Combine with Silhouette.

### 10.2 Silhouette score

**Idea:** for each point, measure how well it fits in its own cluster compared with the nearest other cluster.

For a point $i$:
- $a(i)$ = average distance from $i$ to all other points **in its own cluster** (cohesion).
- $b(i)$ = average distance from $i$ to the points of the **nearest other cluster** (separation).

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}, \qquad s(i) \in [-1, 1]
$$

**Interpretation:**
| Value of $s$ | Meaning |
|---|---|
| close to **+1** | point well matched to its cluster, far from others |
| close to **0** | point on the border between two clusters |
| **negative** | point probably assigned to the wrong cluster |

The **Silhouette score** is the mean of $s(i)$ over all points. Higher = better. A common (informal) reading: > 0.5 reasonable/strong, 0.25–0.5 weak structure, < 0.25 little structure. Treat these thresholds as rough guidelines.

```python
from sklearn.metrics import silhouette_score, silhouette_samples

sil = []
for k in range(2, 11):
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
    sil.append(silhouette_score(X_scaled, lab))

plt.plot(range(2, 11), sil, marker="o")
plt.xlabel("K"); plt.ylabel("Silhouette"); plt.show()
```
- Silhouette needs **at least 2 clusters**.
- A **silhouette plot** (using `silhouette_samples`) shows per-cluster quality and cluster sizes.

### 10.3 ARI — Adjusted Rand Index

**When to use it:** only if you have **true labels** (e.g. a known customer category). It compares your clustering with that ground truth — an **external** metric.

**Idea:** consider every **pair** of points; check if the clustering and the ground truth agree on whether the pair is in the same group or not. The Rand Index counts agreements; ARI **corrects for chance**:

$$
ARI = \frac{RI - E[RI]}{\max(RI) - E[RI]}
$$
- $RI$: Rand Index (fraction of pairs on which both partitions agree)
- $E[RI]$: expected RI for random labelings

**Interpretation:**
| ARI | Meaning |
|---|---|
| 1 | perfect agreement |
| ≈ 0 | no better than random |
| < 0 | worse than random |

ARI does **not** care about the *names* of the clusters (cluster 0 vs. label "A"), only the grouping.

```python
from sklearn.metrics import adjusted_rand_score
ari = adjusted_rand_score(y_true, labels_km)
```
> If your dataset has no true labels, **say so explicitly** in the report and use only Elbow and Silhouette — this is exactly what the document allows.

### 10.4 Metrics summary

| Metric | Type | Needs true labels? | Better when | Used for |
|---|---|---|---|---|
| Inertia / Elbow | Internal | No | lower (but choose the elbow) | choosing K for K-Means |
| Silhouette | Internal | No | higher (max 1) | choosing K, comparing algorithms |
| ARI | External | **Yes** | higher (max 1) | validating against ground truth |

### 💡 Complementary (optional) metrics
Davies–Bouldin (lower is better) and Calinski–Harabasz (higher is better) are not required by the document but can strengthen the report.

---

## 11. Step 7 — Comparing models and choosing the best

### 📄 [From the document]
Compare the models and justify the choice of the best one.

### 💡 How to do it
Build a comparison table of the three algorithms with their best hyperparameters:

| Model | Best hyperparameters | #Clusters | Noise points | Silhouette | ARI (if labels) | Runtime |
|---|---|---|---|---|---|---|
| K-Means | K = … | … | 0 | … | … | … |
| Hierarchical | K = …, linkage = … | … | 0 | … | … | … |
| DBSCAN | eps = …, min_samples = … | … | … | … | … | … |

```python
import time
def evaluate(name, labels, X, y_true=None, t=None):
    mask = labels != -1
    n_cl = len(set(labels[mask]))
    row = {"model": name, "clusters": n_cl, "noise": int((~mask).sum()),
           "silhouette": silhouette_score(X[mask], labels[mask]) if n_cl >= 2 else np.nan}
    if y_true is not None:
        row["ARI"] = adjusted_rand_score(y_true, labels)
    if t is not None:
        row["time_s"] = t
    return row
```

### 💡 Justifying the choice — criteria
1. **Quantitative:** highest Silhouette (and ARI if available).
2. **Stability:** do results stay similar with different `random_state` or small data changes?
3. **Interpretability:** can marketing describe each segment simply?
4. **Practicality:** are segments of reasonable size (not one with 98 % of customers)? Does every customer get a segment (DBSCAN leaves noise)?
5. **Cost:** runtime and scalability.

> A fair comparison note: DBSCAN's noise points are excluded from its Silhouette, which can inflate its score. Mention this when comparing.

---

## 12. Step 8 — Interpretation and limits

### 📄 [From the document]
Analyze the results and the limits of the model.

### 💡 12.1 Profiling the segments
Add the cluster label to the **original (un-scaled)** data and compute statistics per cluster:

```python
df["Cluster"] = labels_km
profile = df.groupby("Cluster")[["Age", "Annual_Income", "Spending_Score"]].agg(["mean", "median", "count"])
print(profile)
```
Then:
- name each segment (e.g. "young high spenders");
- describe size (% of customers);
- propose **actions** (marketing, retention, pricing).

Useful visuals: scatter plots in PCA 2D colored by cluster, bar charts of the mean of each feature per cluster, radar charts, boxplots per cluster.

```python
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels_km, cmap="tab10", s=30)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("Segments in PCA space"); plt.show()
```

### 💡 12.2 Limits to discuss
- **No ground truth:** "the best clustering" is partly subjective.
- **Choice of K** is ambiguous (Elbow vs. Silhouette may disagree).
- **Algorithm assumptions:** K-Means expects round clusters; DBSCAN assumes uniform density.
- **Sensitivity** to scaling, outliers, feature selection and random initialization.
- **PCA information loss** (a 2D view hides variance not captured).
- **Static view:** customers change over time; segments should be recomputed regularly.
- **Data limits:** few features, one dataset, possible bias; segments describe correlations, not causes.
- **Ethics/privacy:** segmentation must respect data-protection rules.

### 💡 12.3 Possible improvements
More features (e.g. RFM), other algorithms (Gaussian Mixture Models), stability analysis, validating segments with a business A/B test.

---

## 13. Complete end-to-end code template

> 💡 Template of my own to organize your notebook. Adapt column names to your dataset.

```python
# =========================
# 0. Imports
# =========================
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram

# =========================
# 1-2. Load and explore
# =========================
df = pd.read_csv("customers.csv")
print(df.shape); df.info(); print(df.describe()); print(df.isna().sum())
features = ["Age", "Annual_Income", "Spending_Score"]   # adapt

# =========================
# 3. Preprocessing
# =========================
df[features] = SimpleImputer(strategy="median").fit_transform(df[features])
X = StandardScaler().fit_transform(df[features])

# Optional PCA
pca = PCA(n_components=0.95)       # keep 95 % of variance
X_pca = pca.fit_transform(X)
X_2d = PCA(n_components=2).fit_transform(X)   # for plotting

# =========================
# 4-6. Choose K for K-Means (Elbow + Silhouette)
# =========================
Ks = range(2, 11)
inertia, sil = [], []
for k in Ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(Ks, inertia, "o-"); ax[0].set_title("Elbow")
ax[1].plot(Ks, sil, "o-");     ax[1].set_title("Silhouette")
plt.show()
best_k = list(Ks)[int(np.argmax(sil))]    # or choose by judgment

# =========================
# 4. Final models
# =========================
lab_km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(X)
lab_hc = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(X)
lab_db = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)     # tune with k-distance graph

# =========================
# 6-7. Evaluation & comparison
# =========================
def sil_safe(X, lab):
    m = lab != -1
    return silhouette_score(X[m], lab[m]) if len(set(lab[m])) >= 2 else np.nan

summary = pd.DataFrame({
    "model": ["KMeans", "Hierarchical", "DBSCAN"],
    "clusters": [len(set(l)) - (1 if -1 in l else 0) for l in (lab_km, lab_hc, lab_db)],
    "noise": [0, 0, int((lab_db == -1).sum())],
    "silhouette": [sil_safe(X, l) for l in (lab_km, lab_hc, lab_db)],
})
print(summary)

# =========================
# 8. Interpretation
# =========================
df["Cluster"] = lab_km
print(df.groupby("Cluster")[features].mean())
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=lab_km, cmap="tab10"); plt.show()
```

---

## 14. Deliverables and report plan

### 📄 [From the document]
- Well-commented **Python notebook**
- **Scientific report**: 8–12 pages
- **Oral presentation**: 10–15 minutes
- **Demonstration** of results and interpretation

### 💡 Suggested report outline (8–12 pages)
1. Introduction and objectives (0.5–1 page)
2. Dataset presentation and exploration (2 pages)
3. Preprocessing (1 page)
4. Methods: K-Means, hierarchical, DBSCAN, PCA, metrics (2 pages)
5. Experiments: hyperparameter tuning, Elbow, Silhouette, (ARI) (2–3 pages)
6. Model comparison (1 page)
7. Interpretation of segments and business recommendations (1–2 pages)
8. Limits and conclusion (0.5–1 page)
9. References

### 💡 Suggested presentation plan (10–15 min)
| Time | Content |
|---|---|
| 1 min | Problem and objectives |
| 2 min | Data and exploration |
| 2 min | Preprocessing and PCA |
| 4 min | Three algorithms and optimization |
| 2 min | Evaluation and comparison |
| 2–3 min | Interpretation, demo, limits |
| Remaining | Questions |

### 💡 Notebook tips
Use Markdown cells for each of the 8 steps, comment every code block, fix `random_state` for reproducibility, and make sure the notebook runs top to bottom.

---

## 15. Common mistakes

1. **Not standardizing** → one feature dominates distances.
2. **Choosing K only by Elbow** when the curve is smooth → also use Silhouette and business sense.
3. **Computing Silhouette with 1 cluster** (undefined) or ignoring DBSCAN noise.
4. **Misusing `GridSearchCV`** without a custom scorer (no labels in clustering).
5. **Interpreting standardized centroids** directly → go back to the original units to describe segments.
6. **Treating outliers carelessly** (deleting valuable customers, or leaving them to distort K-Means).
7. **Using label-encoded numbers for nominal categories** → use one-hot encoding.
8. **Clustering after PCA and not saying so** in the report.
9. **Forgetting `random_state`** → non-reproducible results.
10. **Using ARI without true labels** (impossible) or comparing it directly to Silhouette (different meaning).
11. **Calling a segment "good" because the metric is high**, without checking its business usefulness.

---

## 16. Self-test questions

1. Why is clustering called *unsupervised*?
2. Why must we standardize before K-Means? Give a numerical example.
3. What does PC1 represent? What is the cumulative explained variance used for?
4. Describe the K-Means loop in four steps. What is minimized?
5. What does `n_init` do in K-Means?
6. What is the difference between single, complete, average and Ward linkage?
7. How do you pick the number of clusters from a dendrogram?
8. Define core, border and noise points in DBSCAN. What does label −1 mean?
9. How do you choose `eps`?
10. What do $a(i)$ and $b(i)$ mean in the Silhouette formula? What does $s(i) = -0.3$ imply?
11. When can ARI be used? What does ARI = 0 mean?
12. Why can't `GridSearchCV` be used as-is for clustering, and how can this be solved?
13. Which of the three algorithms can detect outliers, and which needs K in advance?
14. Name three limits of your final model.

<details>
<summary>Short answers</summary>

1. No target variable *y*; the algorithm finds structure on its own.
2. Features with large scales dominate Euclidean distance (income ±1000 vs. age ±30 → age practically ignored).
3. PC1 is the direction of maximum variance; cumulative explained variance tells how much information is kept with $k$ components.
4. Initialize centroids → assign points → recompute centroids → repeat until stable; minimizes inertia (WCSS).
5. Number of runs with different initial centroids; the best (lowest inertia) is kept.
6. They differ in how the distance between two clusters is computed (min, max, mean, or variance increase for Ward).
7. Cut at the level where the largest vertical gap occurs (no merges), then count branches.
8. Core: ≥ `min_samples` neighbors within `eps`; border: near a core but not core; noise: neither; −1 = noise.
9. k-distance graph — take the knee.
10. $a$ = mean intra-cluster distance; $b$ = mean distance to the nearest other cluster; negative $s$ = likely misassigned.
11. Only with true labels; 0 = random-level agreement.
12. It needs a supervised score; use a custom Silhouette scorer or a manual grid loop.
13. DBSCAN detects outliers; K-Means needs K (hierarchical needs a cut level).
14. See Section 12.2.
</details>

---

## 17. Final summary

**The project in one sentence:** *Group customers into meaningful segments using three clustering algorithms, tune and evaluate them with appropriate unsupervised metrics, and interpret the result for business use.*

| Stage | What to do | Tools |
|---|---|---|
| 1. Problem | State context, objectives, task type | — |
| 2. Exploration | Stats, histograms, boxplots, correlations | pandas, seaborn |
| 3. Preprocessing | Missing values, outliers, encoding, **standardization** | `SimpleImputer`, `StandardScaler`, one-hot |
| (PCA) | Reduce dimension, visualize, check explained variance | `PCA` |
| 4. Modeling | **K-Means, Hierarchical, DBSCAN** (≥ 3 algorithms) | scikit-learn, scipy |
| 5. Optimization | Tune K, linkage, eps, min_samples (grid/random search adapted to clustering) | `GridSearchCV`/manual loop |
| 6. Evaluation | **Elbow, Silhouette, ARI (if true labels exist)** | `inertia_`, `silhouette_score`, `adjusted_rand_score` |
| 7. Comparison | Table of models + justified choice | — |
| 8. Interpretation | Profile segments, name them, give actions, discuss limits | `groupby`, plots |
| Deliverables | Notebook, 8–12-page report, 10–15-min presentation, demo | — |

**Key takeaways**
- Clustering = unsupervised; no accuracy, so use **internal metrics** (Elbow, Silhouette) and **ARI only when labels exist**.
- **Standardize first**; PCA helps visualize and reduce redundancy.
- **K-Means**: fast, needs K, round clusters. **Hierarchical**: dendrogram, no early K, costly. **DBSCAN**: density-based, finds any shape, flags noise, sensitive to `eps`.
- The best model is chosen with numbers **and** business interpretability.
- Always discuss the **limits** honestly.

*End of study guide.*
