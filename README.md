# 👥 User Segmentation with K-Means, GMM & PCA

End-to-end **user clustering / customer segmentation** project on the classic **Mall Customers** dataset, implemented as a pure-Python pipeline (no notebooks) that is ready for GitHub and interview discussion.

This project is positioned as a **resume-grade unsupervised learning example**:

- clear **business problem**: segment mall customers into interpretable groups
- clean **feature engineering** on numeric behaviour features
- **K-Means vs Gaussian Mixture (GMM)** comparison
- **model selection for K** using inertia, silhouette score and Davies–Bouldin
- **PCA 2D projection** for visual explanation
- exportable **cluster summary** for product / marketing stakeholders

---

## 1. Problem & Goal

### Business framing

You own (or analyse) a shopping mall and have basic profile data for loyalty-card customers.  
You want to answer:

> *“How many distinct customer segments do we have, and what characterises each segment, if we only look at behaviour-related numeric features?”*

This can drive:

- targeted campaigns (e.g. high-spend, low-frequency vs low-spend, high-frequency)
- differentiated offers by segment
- initial ideas for pricing and product bundles

### ML task

- **Type:** Unsupervised clustering
- **Input:** For each customer, a vector of numeric features
  - `Age`
  - `Annual Income (k$)`
  - `Spending Score (1-100)`
- **Output:**
  - cluster label for each user (e.g. cluster 0…5)
  - PCA 2D coordinates for visualisation
  - per-cluster summary statistics (mean, min, max per feature)

The pipeline picks a reasonable **K (number of clusters)** and **model family** based on clustering metrics.

---

## 2. Dataset

This project uses the well-known **Mall Customer Segmentation** data set (Kaggle):

- typical columns:
  - `CustomerID`
  - `Gender`
  - `Age`
  - `Annual Income (k$)`
  - `Spending Score (1-100)`
- small but realistic tabular dataset (200 rows)

> Due to licensing, the CSV is **not** committed to the repo.  
> Download a “Mall Customers” dataset from Kaggle (for example, *Mall Customer Segmentation Data* or similar) and save it as:

```text
  data/
    mall_customers.csv
```

### Features used for clustering

The core clustering pipeline uses **only numeric, behaviour-related features**:

- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

Deliberately **excluded** from the model:

- `CustomerID` – identifier only, would create meaningless clusters based on ID.
- `Gender` – kept out of the model to:
  - avoid spurious “segmentation by gender only”
  - keep the example focused on **behaviour** instead of demographics.

Gender or other categorical attributes can always be used later for **describing** clusters (“cluster 3 is mostly female, high-spend”), but they do **not** drive the clustering itself.

---

## 3. Project Structure

```text
/
├─ data/
│   └─ mall_customers.csv                 # mall customer dataset (not tracked)
├─ output/
│   ├─ plots/
│   │   ├─ elbow_inertia.png              # inertia vs K for K-Means
│   │   ├─ silhouette_kmeans_vs_gmm.png   # silhouette vs K for both models
│   │   └─ pca_clusters.png               # 2D PCA scatter with cluster labels
│   ├─ summary/
│   │   ├─ customers_with_clusters.csv    # original data + cluster + PCA coords
│   │   └─ cluster_summary.csv            # per-cluster stats for PMs
│   └─ metrics/
│       └─ clustering_metrics.json        # metrics for all K and both models
├─ src/
│   └─ run_user_clustering.py             # main clustering pipeline (K-Means + GMM + PCA)
├─ tests/
│   └─ test_clustering_pipeline.py        # basic smoke tests on the pipeline
├─ requirements.txt
└─ README.md
```

---

## 4. Installation

### 4.1. Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

### 4.2. Install dependencies

```bash
pip install -r requirements.txt
```

Minimal stack:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`

---

## 5. Running the Clustering Pipeline

From the project root:

```bash
python -m src.run_user_clustering
```

Example console output:

```text
[INFO] Loaded raw data from data/mall_customers.csv
[INFO] Raw shape: 200 rows × 5 columns
[CLEAN] No rows dropped due to missing numeric features
[INFO] Numeric feature matrix shape: 200 × 3
[INFO] Numeric features used: ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
[SCALE] Fitted StandardScaler on 200 samples, 3 features

[MODEL] Evaluating K-Means across K range:
  [KMEANS] k= 2 | inertia=   389.39 | silhouette= 0.335 | davies_bouldin= 1.261
  [KMEANS] k= 3 | inertia=   295.21 | silhouette= 0.358 | davies_bouldin= 1.050
  [KMEANS] k= 4 | inertia=   205.23 | silhouette= 0.404 | davies_bouldin= 0.931
  [KMEANS] k= 5 | inertia=   168.25 | silhouette= 0.417 | davies_bouldin= 0.875
  [KMEANS] k= 6 | inertia=   133.87 | silhouette= 0.428 | davies_bouldin= 0.825
  ...

[MODEL] Evaluating GaussianMixture across K range:
  [GMM]    k= 2 | silhouette= 0.329 | davies_bouldin= 1.265
  [GMM]    k= 3 | silhouette= 0.335 | davies_bouldin= 1.019
  ...
  [GMM]    k= 6 | silhouette= 0.400 | davies_bouldin= 0.893

[SELECT] Best K for K-Means: k=6, silhouette=0.428
[SELECT] Best K for GMM:     k=6, silhouette=0.400

[SELECT] Best model: KMEANS with k=6 (silhouette=0.428)
[PCA] Fitted PCA with 2 components; explained variance ratio (first 2): [0.44 0.33]
[SAVE] Saved customers_with_clusters to output/summary/customers_with_clusters.csv
[SAVE] Saved cluster_summary to output/summary/cluster_summary.csv
[SAVE] Saved clustering metrics to output/metrics/clustering_metrics.json
[PLOT] Saved elbow curve to output/plots/elbow_inertia.png
[PLOT] Saved silhouette comparison to output/plots/silhouette_kmeans_vs_gmm.png
[PLOT] Saved PCA cluster scatter to output/plots/pca_clusters.png

[DONE] Clustering pipeline finished successfully.
[SUMMARY] Best model: KMEANS with k=6
```

After the run, all plots, metrics and summaries are available in the `output/` folder.

---

## 6. Under the Hood

### 6.1. Data loading & cleaning

The pipeline:

1. Loads `mall_customers.csv` from `data/`.
2. Verifies required columns:
   - `Age`
   - `Annual Income (k$)`
   - `Spending Score (1-100)`
3. Drops rows with missing values in *these numeric features* (if any).
4. Keeps only the numeric matrix `X` for clustering, but also keeps the original DataFrame for later merging.

This design keeps the core clustering logic **decoupled** from CSV details, so you can plug in another user dataset with the same feature names.

### 6.2. Scaling

Because K-Means and GMM are distance-based, all numeric features are standardised:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

- Mean ≈ 0
- Standard deviation ≈ 1

This prevents e.g. `Annual Income (k$)` from dominating `Spending Score` simply because it is on a larger numeric scale.

### 6.3. Models: K-Means vs Gaussian Mixture

Two clustering models are evaluated on the same scaled features:

1. **K-Means** (`sklearn.cluster.KMeans`)
   - hard clustering: each user belongs to exactly one cluster
   - optimises **inertia** (sum of squared distances to centroids)
   - fast and easy to explain to non-ML stakeholders

2. **GaussianMixture** (`sklearn.mixture.GaussianMixture`)
   - soft clustering: each user has a probability for each cluster
   - models each cluster as a multivariate Gaussian
   - can handle **elliptical** clusters better than K-Means

Why both?

- K-Means is the de-facto baseline for segmentation.
- GMM is a natural next step: if clusters are not perfectly spherical, it can sometimes achieve better separation.

### 6.4. Choosing K and comparing models

For a range of `K` (default: 2–10), the pipeline computes:

- **K-Means:**
  - inertia
  - silhouette score
  - Davies–Bouldin index

- **GMM:**
  - silhouette score
  - Davies–Bouldin index

#### Metrics intuition

- **Inertia** (lower is better): how tight clusters are; always decreases with larger K.
- **Silhouette score** (between -1 and 1, higher is better): trade-off between intra-cluster cohesion and inter-cluster separation.
- **Davies–Bouldin index** (lower is better): average similarity between clusters (within-variance / between-distance).

Because inertia alone always prefers larger K, the pipeline uses:

- inertia mainly for **Elbow plot** (visual inspection),
- **silhouette** as the primary quantitative criterion,
- **Davies–Bouldin** as an extra sanity-check metric.

#### Model & K selection

1. For each model, find the `k` with **maximum silhouette score**:
   - Best K for K-Means
   - Best K for GMM
2. Compare the **best silhouettes** across the two models.
3. Select the overall best `(model, K)` combination.

In the sample run above:

- Best K-Means: `k = 6`, silhouette ≈ 0.428
- Best GMM: `k = 6`, silhouette ≈ 0.400
- → Final choice: **K-Means with K = 6**

This gives a compact, interpretable segmentation while keeping clusters reasonably well-separated.

---

## 7. PCA & Visualisation

To visualise clusters in 2D, the pipeline applies **Principal Component Analysis (PCA)** on the scaled features:

```python
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
```

- `pca_clusters.png` shows a scatter plot of customers in the PCA space:
  - each point: a customer
  - colour: assigned cluster
- The explained variance ratio of the first two components is logged, e.g.:

  ```text
  [PCA] explained_variance_ratio_ = [0.44, 0.33]
  ```

  meaning that ≈77% of the variance is captured in the 2D plot — good enough for intuitive visualisation.

---

## 8. Outputs & How to Read Them

### 8.1. customers_with_clusters.csv

Location:

```text
output/summary/customers_with_clusters.csv
```

Columns include:

- original CSV columns:
  - `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`
- clustering columns:
  - `cluster` – cluster id (0…K-1)
  - `pca_x`, `pca_y` – 2D coordinates for plotting

You can use this file to:

- join with other business tables
- drill down into specific clusters
- debug outliers (customers on the “edge” of clusters in PCA space)

### 8.2. cluster_summary.csv

Location:

```text
output/summary/cluster_summary.csv
```

Each row = one cluster. Example (truncated):

```text
cluster, count, Age_mean, Annual Income (k$)_mean, Spending Score (1-100)_mean, ...
0, 26, 45.2, 55.8, 40.3, ...
1, 35, 25.5, 30.1, 75.2, ...
...
```

Typical statistics:

- `count` – how many customers in this cluster
- `Age_*` – mean / min / max age
- `Annual Income (k$)_*`
- `Spending Score (1-100)_*`

This is the main file you'd show to a **Product Manager / Marketing lead**.  
It lets you write sentences like:

- “Cluster 0: mid-age, mid-income, low-spend customers (potential to upsell).”
- “Cluster 3: young, high-spend, mid-income customers (likely brand enthusiasts).”

### 8.3. clustering_metrics.json

Location:

```text
output/metrics/clustering_metrics.json
```

Contains:

- K-Means metrics for each K:
  - inertia
  - silhouette
  - Davies–Bouldin
- GMM metrics for each K:
  - silhouette
  - Davies–Bouldin
- final best model and K:

```jsonc
{
  "kmeans": {
    "2": {"inertia": 389.39, "silhouette": 0.335, "davies_bouldin": 1.261},
    "3": {"inertia": 295.21, "silhouette": 0.358, "davies_bouldin": 1.050},
    ...
  },
  "gmm": {
    "2": {"silhouette": 0.329, "davies_bouldin": 1.265},
    ...
  },
  "best_model": "KMEANS",
  "best_k": 6
}
```

You can use this to:

- retro-fit a different selection rule (e.g. prefer simpler model if metrics are close),
- compare runs across datasets.

### 8.4. Plots

All saved under `output/plots/`:

#### Elbow curve – `elbow_inertia.png`

Shows **inertia vs K** for K-Means.  
Used primarily as a qualitative check (look for the “elbow”).

```markdown
![Elbow curve (K-Means inertia)](/output/plots/elbow_inertia.png)
```

#### Silhouette comparison – `silhouette_kmeans_vs_gmm.png`

Side-by-side curves:

- `silhouette(K)` for K-Means
- `silhouette(K)` for GMM

```markdown
![Silhouette scores for K-Means vs GMM](output/plots/silhouette_kmeans_vs_gmm.png)
```

This makes the **model selection story** visually obvious.

#### PCA cluster scatter – `pca_clusters.png`

2D scatter of customers in PCA space, coloured by cluster.

```markdown
![PCA 2D cluster projection](output/plots/pca_clusters.png)
```

Very helpful when explaining clusters to non-technical stakeholders.

---

## 9. Risk & Limitations (for interview discussion)

Even though this is an unsupervised toy dataset, the README explicitly addresses common ML concerns.

### 9.1. Data leakage

- There is **no supervised target label** here, so classic leakage is limited.
- However, we **avoid using**:
  - `CustomerID` – would leak arbitrary ordering/ID into the distance metric.
  - any future/outcome information (e.g. post-campaign response) – if present in future versions of the dataset.

Rule of thumb documented in code / README:

> Features should reflect **current profile / behaviour**, not **future outcomes** that would not be known at segmentation time.

### 9.2. Overfitting in clustering

In clustering, “overfitting” often manifests as:

- choosing **very large K**, giving many tiny clusters that are not actionable.

Mitigations used:

- restrict K search range to a **business-reasonable range** (default 2–10),
- use **silhouette** and **Davies–Bouldin** to penalise over-fragmented clusters,
- document that marketing/product teams rarely want more than ~5–8 segments.

### 9.3. Drift

The Mall dataset is static and has no time dimension, but the README discusses:

- in a real system, new cohorts of users / macro-economic changes can shift:
  - age distribution
  - income distribution
  - spending behaviour
- potential responses:
  - periodic re-training of the clustering model
  - monitoring feature distributions (e.g. with histograms per month)
  - alerting when distributions shift significantly.

These points make the project easier to defend in a production / MLOps conversation.

---

## 10. Testing

The project treats the clustering code as production Python, not just a notebook.

### 10.1. Running tests

```bash
python -m pytest
```

Example expectations:

- `test_clustering_pipeline.py`:
  - loads a small synthetic sample or the real CSV (if available),
  - runs the main `run_user_clustering()` entry point on a reduced dataset,
  - asserts that:
    - `customers_with_clusters.csv` exists and has expected columns,
    - `cluster_summary.csv` exists and has one row per cluster,
    - `clustering_metrics.json` has entries for both `kmeans` and `gmm`,
    - best model and best K are within the configured search range.

This is enough to guard against accidental refactors that break the pipeline.

---

## 11. Short Farsi Summary / توضیح کوتاه فارسی

این ریپو یک پروژه‌ی **خوشه‌بندی کاربران** (user segmentation) است که روی دیتاست کلاسیک **Mall Customers** اجرا می‌شود:

- فقط با **سه فیچر عددی** (`Age`, `Annual Income`, `Spending Score`) کار می‌کند.
- داده‌ها را با `StandardScaler` نرمال می‌کند.
- دو مدل را مقایسه می‌کند:
  - **K-Means**
  - **Gaussian Mixture (GMM)**
- برای انتخاب K:
  - از **Elbow (inertia)**،
  - **Silhouette score**،
  - و **Davies–Bouldin** استفاده می‌کند.
- در نهایت بهترین مدل و K را انتخاب می‌کند (در یک ران نمونه: `K-Means` با `K=6`).

خروجی‌ها:

- فایل `customers_with_clusters.csv` که داده‌ی اصلی + شماره‌ی خوشه + مختصات PCA دارد.
- فایل `cluster_summary.csv` که خلاصه‌ی هر خوشه (میانگین، مین/مکس سن، درآمد، امتیاز خرج‌کردن و …) را می‌دهد؛ مناسب برای مدیر محصول/مارکتینگ.
- نمودارهای:
  - Elbow،
  - Silhouette برای K-Means و GMM،
  - Scatter دو بعدی PCA با رنگ‌بندی خوشه‌ها.

این پروژه برای فاز «unsupervised / clustering» در مسیر ML، یک مثال **رزومه‌محور و قابل دفاع در مصاحبه** است:  
می‌توانی دقیق توضیح بدهی مسئله چه بوده، چه فیچرهایی را چرا انتخاب کردی، چه مدل‌هایی را تست کردی، چرا K=۶ شد، و با چه معیارهایی تصمیم گرفتی.

---

## 12. License

```text
MIT License

Copyright (c) 2025 Mohammad Eslamnia
...
```
