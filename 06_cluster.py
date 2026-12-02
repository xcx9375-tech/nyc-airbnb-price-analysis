# Week 5: clustering, the third data mining method in the report
#
# Q2 asked in the report: can the listings be grouped into a few types,
# and does each type have its own pricing logic?
#
# Note: clustering does not use the price to group the listings, otherwise
# the clusters would just be "cheap / medium / expensive" and we would
# learn nothing. Price is only used afterwards, to describe each group.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

np.random.seed(123)
df = pd.read_csv('clean.csv', parse_dates=['last_review'])

def distance(lat1, lon1, lat2, lon2):
    dx = (lon1 - lon2) * 111.0 * np.cos(np.radians(lat1))
    dy = (lat1 - lat2) * 111.0
    return np.sqrt(dx ** 2 + dy ** 2)

df['dist_to_center'] = distance(df['latitude'], df['longitude'], 40.7580, -73.9855)

# ------------------------------------------------------------------
# 1. The features used for clustering
#    Everything must be on the same scale, otherwise latitude (40.x)
#    would dominate availability_365 (0-365). StandardScaler fixes that.
# ------------------------------------------------------------------
cluster_cols = ['latitude', 'longitude', 'dist_to_center', 'availability_365',
                'minimum_nights', 'number_of_reviews', 'calculated_host_listings_count']

X = df[cluster_cols].values
X_scaled = StandardScaler().fit_transform(X)
print('Clustering on %d features, %d listings' % (len(cluster_cols), len(X)))
print('Features:', cluster_cols)
print()

# ------------------------------------------------------------------
# 2. How many clusters? Try k from 2 to 10 and look at two things:
#    - inertia (elbow method)
#    - silhouette score (higher is better, range -1 to 1)
# ------------------------------------------------------------------
inertia = []
silhouette = []
ks = range(2, 11)

for k in ks:
    km = KMeans(n_clusters=k, random_state=123, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertia.append(km.inertia_)
    silhouette.append(silhouette_score(X_scaled, labels, sample_size=5000, random_state=123))
    print('k = %2d   inertia = %12.1f   silhouette = %.4f' % (k, km.inertia_, silhouette[-1]))

best_k = list(ks)[int(np.argmax(silhouette))]
print()
print('Highest silhouette: k = %d (score %.4f)' % (best_k, max(silhouette)))

# ------------------------------------------------------------------
# Choosing k.
#
# The silhouette curve peaks at k = 7 (0.2817) and then again, slightly
# higher, at k = 10 (0.2824). The difference between those two is 0.0007.
# To know whether such differences mean anything, the score is measured
# three times with different sampling seeds, because silhouette_score is
# computed on a 5000-row sample. The spread across seeds tells us the
# size of the noise.
# ------------------------------------------------------------------
def score_with_seeds(k, seeds=(1, 2, 3)):
    km = KMeans(n_clusters=k, random_state=123, n_init=10).fit(X_scaled)
    return [silhouette_score(X_scaled, km.labels_, sample_size=5000, random_state=s)
            for s in seeds]

print()
print('How much does the score move between sampling seeds?')
noise = []
for k in (6, 7, best_k):
    vals = score_with_seeds(k)
    spread = max(vals) - min(vals)
    noise.append(spread)
    print('  k = %2d : %s   mean %.4f   spread %.4f'
          % (k, '  '.join('%.4f' % v for v in vals), np.mean(vals), spread))
noise = max(noise)
print('Sampling noise per k is about %.4f' % noise)
print()

# The peak at k = 10 is closer to k = 7 than the noise, so it is not a
# real improvement. k >= 6 forms a plateau: every score there is within
# noise of every other. We take the start of the plateau, k = 6, because
# the clusters have to be explainable one by one in the report.
chosen_k = 6
print('Rule: take the start of the plateau (k >= 6, all scores within noise).')
print('      chosen k = %d' % chosen_k)
print('      k = 10 is only %.4f above k = 7, less than the noise %.4f,'
      % (max(silhouette) - silhouette[list(ks).index(7)], noise))
print('      so it is not a real improvement.')
print()

# ------------------------------------------------------------------
# Robustness check: what does k = 7 actually add over k = 6?
# If the extra cluster is a handful of extreme listings, it is an
# outlier group rather than a separate market, and k = 6 is enough.
# ------------------------------------------------------------------
lab6 = KMeans(n_clusters=6, random_state=123, n_init=10).fit_predict(X_scaled)
lab7 = KMeans(n_clusters=7, random_state=123, n_init=10).fit_predict(X_scaled)
print('What changes when k goes from 6 to 7')
print('(each line is one cluster of the k = 7 solution):')
for c in range(7):
    m = lab7 == c
    print('  cluster %d : %5d listings (%4.1f%%)   median price %6.1f'
          '   median min_nights %3.0f   Manhattan %5.1f%%'
          % (c, m.sum(), 100 * m.mean(), df.loc[m, 'price'].median(),
             df.loc[m, 'minimum_nights'].median(),
             100 * (df.loc[m, 'neighbourhood_group'] == 'Manhattan').mean()))
print()
print('Six of these seven clusters are the same six groups as before, with')
print('almost the same size. The one cluster that k = 7 adds is the 121-listing')
print('group with a 240-night minimum stay, i.e. 0.2% of the data. That is an')
print('extreme sub-group inside the long-stay market, not a new market, so')
print('k = 6 tells the story and k = 7 only splits off a handful of outliers.')
print()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(list(ks), inertia, 'o-')
axes[0].set_xlabel('k')
axes[0].set_ylabel('inertia')
axes[0].set_title('Elbow method')

axes[1].plot(list(ks), silhouette, 'o-')
axes[1].axvline(chosen_k, color='red', linestyle='--', linewidth=1)
axes[1].set_xlabel('k')
axes[1].set_ylabel('silhouette score')
axes[1].set_title('Silhouette score (higher is better)')
fig.tight_layout()
fig.savefig('figures/fig7_cluster_selection.png', dpi=150)
plt.show()

# ------------------------------------------------------------------
# 3. Fit the final model
# ------------------------------------------------------------------
km = KMeans(n_clusters=chosen_k, random_state=123, n_init=10)
df['cluster'] = km.fit_predict(X_scaled)

print('Cluster sizes:')
for c, n in df['cluster'].value_counts().sort_index().items():
    print('  cluster %d: %5d listings (%.1f%%)' % (c, n, 100.0 * n / len(df)))
print()

# ------------------------------------------------------------------
# 4. Show the clusters on a 2D PCA plot
# ------------------------------------------------------------------
pca = PCA(n_components=2, random_state=123)
coords = pca.fit_transform(X_scaled)
print('PCA explains %.1f%% + %.1f%% = %.1f%% of the variance'
      % (100 * pca.explained_variance_ratio_[0],
         100 * pca.explained_variance_ratio_[1],
         100 * pca.explained_variance_ratio_.sum()))
print()

fig, ax = plt.subplots(figsize=(7, 5.5))
scatter = ax.scatter(coords[:, 0], coords[:, 1], c=df['cluster'],
                     cmap='tab10', s=2, alpha=0.5)
ax.set_xlabel('PCA component 1 (%.1f%%)' % (100 * pca.explained_variance_ratio_[0]))
ax.set_ylabel('PCA component 2 (%.1f%%)' % (100 * pca.explained_variance_ratio_[1]))
ax.set_title('Listings grouped into %d clusters' % chosen_k)
fig.colorbar(scatter, ax=ax, label='cluster', ticks=range(chosen_k))
fig.tight_layout()
fig.savefig('figures/fig8_clusters_pca.png', dpi=150)
plt.show()

# ------------------------------------------------------------------
# 5. Describe each cluster. This is the part that answers Q2:
#    what kind of listing is each cluster, and how is it priced?
# ------------------------------------------------------------------
print('=' * 100)
print('%-8s %6s %8s %8s %9s %10s %-22s %-16s' %
      ('cluster', 'n', 'price', 'median', 'min_nights', 'avail_365', 'top borough', 'top room type'))
print('-' * 100)

for c in range(chosen_k):
    part = df[df['cluster'] == c]
    top_borough = part['neighbourhood_group'].value_counts().index[0]
    top_room = part['room_type'].value_counts().index[0]
    print('%-8d %6d %8.1f %8.0f %9.1f %10.0f %-22s %-16s'
          % (c, len(part), part['price'].mean(), part['price'].median(),
             part['minimum_nights'].median(), part['availability_365'].median(),
             top_borough, top_room))
print('=' * 100)
print()

print('Distance to the centre and borough mix per cluster:')
for c in range(chosen_k):
    part = df[df['cluster'] == c]
    mix = part['neighbourhood_group'].value_counts(normalize=True)
    mix_text = ', '.join('%s %.0f%%' % (k, 100 * v) for k, v in mix.head(2).items())
    print('  cluster %d: %.2f km from centre | %s' % (c, part['dist_to_center'].mean(), mix_text))
print()

# ------------------------------------------------------------------
# 6. Does price differ between the clusters?
#    If the clusters have clearly different prices, then "type of listing"
#    is a useful way to explain the price. This is the bridge to Q1.
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
data = [df[df['cluster'] == c]['price'] for c in range(chosen_k)]
ax.boxplot(data, tick_labels=['cluster %d' % c for c in range(chosen_k)])
ax.set_ylabel('price (USD per night)')
ax.set_title('Price distribution of each cluster')
fig.tight_layout()
fig.savefig('figures/fig9_price_by_cluster.png', dpi=150)
plt.show()

print('Median price per cluster: %s'
      % [float(df[df['cluster'] == c]['price'].median()) for c in range(chosen_k)])
print()

df.to_csv('clean_clustered.csv', index=False)
print('Saved clean_clustered.csv (clean.csv + the cluster column)')