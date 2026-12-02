# Result summary

All numbers below are printed by 03_clean.py, 04_eda.py, 05_model.py and
06_cluster.py, collected here so they can be copied into the report.
Random seeds are fixed, so re-running the scripts reproduces them exactly.

## 1. Data

| Item | Value |
| --- | --- |
| Raw file | AB_NYC_2019.csv |
| Raw shape | 48895 rows x 16 columns |
| Clean shape | 48410 rows x 19 columns |
| Rows removed by cleaning | 485 (1.0%) |
| Rows kept | 99.0% |
| price missing before cleaning | 0 |
| price == 0 before cleaning | 11 |
| price > 799 before cleaning | 474 |
| reviews_per_month missing | 10052 |
| Date range of last_review | 2011-03-28 to 2019-07-08 |

Price after cleaning: mean 137.58, median 105, std 103.78, min 10, max 799

Rows per borough:
- Manhattan: 21312 (44.0%)
- Brooklyn: 19992 (41.3%)
- Queens: 5650 (11.7%)
- Bronx: 1087 (2.2%)
- Staten Island: 369 (0.8%)

Rows per room type:
- Entire home/apt: 25022 (51.7%)
- Private room: 22237 (45.9%)
- Shared room: 1151 (2.4%)

## 2. Exploratory analysis

Median price per borough:
- Manhattan: 149
- Brooklyn: 90
- Queens: 75
- Staten Island: 75
- Bronx: 65

Median price per room type:
- Entire home/apt: 160
- Private room: 70
- Shared room: 45

Correlation of each numeric feature with price:
- longitude: -0.2736
- number_of_reviews: -0.0556
- reviews_per_month: -0.0531
- minimum_nights: +0.0244
- latitude: +0.0671
- availability_365: +0.1133
- calculated_host_listings_count: +0.1513

## 3. Regression models

Training rows: 36307, testing rows: 12103, features: 16

| Model | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| Baseline (median = 105) | 69.11 | 108.32 | -0.098 |
| LinearRegression, price | 51.43 | 81.69 | 0.376 |
| LinearRegression, log_price | 47.07 | 82.26 | 0.367 |
| Ridge, log_price | 47.07 | 82.26 | 0.367 |
| RandomForest, log_price | 41.96 | 73.35 | 0.497 |

Check: the standardised model has the same test MAE (47.07).

Standardised coefficients on log_price:

| Feature | Coefficient | Effect on price |
| --- | --- | --- |
| room_type_Entire home/apt | +0.1965 | +21.7% |
| dist_to_center | -0.1637 | -15.1% |
| room_type_Private room | -0.1629 | -15.0% |
| room_type_Shared room | -0.1117 | -10.6% |
| latitude | -0.1017 | -9.7% |
| availability_365 | +0.0885 | +9.3% |
| neighbourhood_group_Manhattan | +0.0740 | +7.7% |
| neighbourhood_group_Brooklyn | -0.0590 | -5.7% |
| minimum_nights | -0.0492 | -4.8% |
| neighbourhood_group_Queens | -0.0279 | -2.8% |
| number_of_reviews | -0.0210 | -2.1% |
| neighbourhood_group_Bronx | +0.0175 | +1.8% |
| neighbourhood_group_Staten Island | -0.0149 | -1.5% |
| longitude | -0.0144 | -1.4% |
| reviews_per_month | -0.0073 | -0.7% |
| calculated_host_listings_count | -0.0001 | -0.0% |

RandomForest feature importance:

| Feature | Importance |
| --- | --- |
| room_type_Entire home/apt | 0.492 |
| dist_to_center | 0.169 |
| longitude | 0.097 |
| availability_365 | 0.057 |
| latitude | 0.046 |
| reviews_per_month | 0.038 |
| minimum_nights | 0.036 |
| number_of_reviews | 0.031 |
| calculated_host_listings_count | 0.023 |
| room_type_Private room | 0.006 |
| room_type_Shared room | 0.003 |
| neighbourhood_group_Manhattan | 0.001 |
| neighbourhood_group_Brooklyn | 0.000 |
| neighbourhood_group_Queens | 0.000 |
| neighbourhood_group_Bronx | 0.000 |
| neighbourhood_group_Staten Island | 0.000 |

## 4. Clusters

KMeans on 7 standardised features (price NOT used for clustering).
The number of clusters k was chosen from the silhouette score, see the
next section for the exact argument.

| Cluster | n | Share | Mean price | Median price | Median min nights | Median avail 365 | Main borough | Main room type | km to centre |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 8965 | 18.5% | 169.1 | 132 | 4 | 318 | Manhattan | Entire home/apt | 5.2 |
| 1 | 19458 | 40.2% | 149.7 | 125 | 3 | 0 | Manhattan | Entire home/apt | 4.6 |
| 2 | 12916 | 26.7% | 105.0 | 80 | 2 | 9 | Brooklyn | Private room | 10.3 |
| 3 | 3287 | 6.8% | 128.6 | 107 | 2 | 203 | Brooklyn | Entire home/apt | 6.9 |
| 4 | 3225 | 6.7% | 92.8 | 70 | 2 | 166 | Queens | Private room | 15.6 |
| 5 | 559 | 1.2% | 273.9 | 252 | 29 | 317 | Manhattan | Entire home/apt | 3.8 |

Median price of each cluster, from cheapest to most expensive:
- cluster 4: 70
- cluster 2: 80
- cluster 3: 107
- cluster 1: 125
- cluster 0: 132
- cluster 5: 252

## 5. How the number of clusters was chosen

The silhouette score is computed on a 5000-row sample, so the same k
gives slightly different values with a different sampling seed. The
scores below are re-computed here for the record.

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| silhouette | 0.2138 | 0.2341 | 0.2318 | 0.2580 | 0.2710 | 0.2817 | 0.2720 | 0.2766 | 0.2824 |

The curve rises to k = 7 (0.2817), dips at k = 8, and peaks again at
k = 10 (0.2824). The gap between those two peaks is only 0.0007.
To judge whether such a gap means anything, the score was measured with
three sampling seeds per k:

- k =  6: 0.2768  0.2780  0.2741  spread 0.0040
- k =  7: 0.2842  0.2808  0.2819  spread 0.0034
- k = 10: 0.2868  0.2849  0.2840  spread 0.0028

Sampling noise is about 0.0040 per k. That is four times larger than the
distance between the k = 7 and k = 10 peaks, so k = 10 is not a real
improvement over k = 7. From k = 6 onwards every score sits inside the
noise band, so the curve has entered a plateau there.

We take the start of the plateau, k = 6, because the clusters have to be
explained one by one in the report. The alternative was k = 7, which is
the highest point before the plateau. What k = 7 adds over k = 6 is a
single extra group:

| Cluster of the k=7 solution | n | Share | Median price | Median min nights | Manhattan |
| --- | --- | --- | --- | --- | --- |
| 0 | 12805 | 26.5% | 80 | 2 | 0.0% |
| 1 | 3195 | 6.6% | 70 | 2 | 0.5% |
| 2 | 3224 | 6.7% | 108 | 2 | 40.4% |
| 3 | 121 | 0.2% | 115 | 240 | 58.7% |
| 4 | 19276 | 39.8% | 125 | 3 | 72.4% |
| 5 | 559 | 1.2% | 252 | 29 | 99.6% |
| 6 | 9230 | 19.1% | 130 | 3 | 58.7% |

Six of the seven clusters are the same six groups as in the k = 6
solution, with almost the same size. The group k = 7 adds has only 121
listings (0.2%) and a median minimum stay of 240 nights, i.e. it is an
extreme sub-group inside the long-stay market rather than a separate
market. Splitting it off buys 0.011 of silhouette (about three times
the noise) but adds a cluster that cannot be described as a market of
its own, so k = 6 is what the report uses.

One more thing worth stating: the silhouette score itself is low in
absolute terms (about 0.27, where above 0.5 would indicate clear
structure). The clusters overlap substantially. The clustering is used
here to expose one contrasted group (cluster 5), not to claim a clean
segmentation of the market.

## 6. Figures

| File | Content |
| --- | --- |
| figures/fig1_price_distribution.png | price before and after the log transform |
| figures/fig2_price_by_borough.png | price per borough |
| figures/fig3_price_map.png | every listing on the map, coloured by price |
| figures/fig4_price_by_room_type.png | price per room type |
| figures/fig5_correlation.png | correlation heat map |
| figures/fig6_reviews_vs_price.png | number of reviews vs price |
| figures/fig7_cluster_selection.png | elbow and silhouette curves |
| figures/fig8_clusters_pca.png | the six clusters in 2D (PCA) |
| figures/fig9_price_by_cluster.png | price distribution of each cluster |

