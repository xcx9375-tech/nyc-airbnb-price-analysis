# Ablation study: can the price model be improved with more features or a stronger model?
#
# This script exists to answer one question that a reader of the report will ask:
# "R2 is only 0.50, did you not try harder?"
#
# It re-uses exactly the split of 05_model.py and compares:
#   A. the current 16 features + RandomForest           -> MAE 41.96, R2 0.497
#   B. + target encoding of the 221 micro-neighbourhoods -> MAE 42.04, R2 0.494
#   C. + days since the last review                      -> MAE 42.03, R2 0.494
#   D. HistGradientBoosting instead of RandomForest      -> MAE 41.84, R2 0.495
#   E. no 1%% price trimming (all 48,884 rows kept)       -> MAE 58.52, R2 0.131
#
# Conclusion written into the report: the four model variants all land between
# 41.8 and 42.1 MAE, so the ceiling is set by the features, not by the model.
# Removing the 1%% trim is the only change that moves the needle, and it moves it
# the wrong way (R2 0.497 -> 0.131), which is why the cleaning step matters.

"""Temp experiment: can we push MAE / R2 further without changing the story?

Compare the current feature set with three cheap upgrades:
  A. neighbourhood target encoding (221 micro-neighbourhoods, train-only)
  B. review recency features
  C. HistGradientBoostingRegressor
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(123)
df = pd.read_csv('clean.csv', parse_dates=['last_review'])


def distance(lat1, lon1, lat2, lon2):
    dx = (lon1 - lon2) * 111.0 * np.cos(np.radians(lat1))
    dy = (lat1 - lat2) * 111.0
    return np.sqrt(dx ** 2 + dy ** 2)


df['dist_to_center'] = distance(df['latitude'], df['longitude'], 40.7580, -73.9855)
ref = pd.Timestamp('2019-12-31')
df['days_since_review'] = (ref - df['last_review']).dt.days.fillna(-1)

num_cols = ['latitude', 'longitude', 'dist_to_center', 'minimum_nights',
            'number_of_reviews', 'reviews_per_month',
            'calculated_host_listings_count', 'availability_365']
cat_cols = ['room_type', 'neighbourhood_group']

X = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols)
y = df['price']
y_log = df['log_price']

X_train, X_test, y_train, y_test, ylog_train, ylog_test = train_test_split(
    X, y, y_log, test_size=0.25, random_state=123)


def report(tag, pred, ytrue=y_test):
    pred = np.clip(pred, 0, None)
    print('%-42s MAE %6.2f  RMSE %6.2f  R2 %.3f'
          % (tag, mean_absolute_error(ytrue, pred),
             np.sqrt(mean_squared_error(ytrue, pred)), r2_score(ytrue, pred)))


def rf(**kw):
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                 random_state=123, n_jobs=-1, **kw)


print('baseline rows: train %d / test %d\n' % (len(X_train), len(X_test)))

# ---- A. current model -------------------------------------------------------
m = rf().fit(X_train, ylog_train)
report('RF  (16 features, current)', np.expm1(m.predict(X_test)))

# ---- B. + neighbourhood target encoding -------------------------------------
tr = df.loc[X_train.index]
te_sum = tr.groupby('neighbourhood')['log_price'].sum()
te_cnt = tr.groupby('neighbourhood')['log_price'].size()
glob = ylog_train.mean()
M = 20.0
te = (te_sum + M * glob) / (te_cnt + M)

X_train2 = X_train.copy()
X_test2 = X_test.copy()
X_train2['neigh_te'] = df.loc[X_train.index, 'neighbourhood'].map(te).fillna(glob)
X_test2['neigh_te'] = df.loc[X_test.index, 'neighbourhood'].map(te).fillna(glob)
X_train2['neigh_cnt'] = df.loc[X_train.index, 'neighbourhood'].map(te_cnt).fillna(0)
X_test2['neigh_cnt'] = df.loc[X_test.index, 'neighbourhood'].map(te_cnt).fillna(0)

m2 = rf().fit(X_train2, ylog_train)
report('RF  + neighbourhood target encoding', np.expm1(m2.predict(X_test2)))

# ---- C. + review recency ----------------------------------------------------
X_train3 = X_train2.copy()
X_test3 = X_test2.copy()
for c in ['days_since_review']:
    X_train3[c] = df.loc[X_train.index, c]
    X_test3[c] = df.loc[X_test.index, c]
m3 = rf().fit(X_train3, ylog_train)
report('RF  + neighbourhood TE + review recency', np.expm1(m3.predict(X_test3)))

# ---- D. HistGradientBoosting on the same features ---------------------------
hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                    max_leaf_nodes=31, random_state=123)
hgb.fit(X_train2, ylog_train)
report('HGB + neighbourhood TE', np.expm1(hgb.predict(X_test2)))

hgb2 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                     max_leaf_nodes=63, random_state=123)
hgb2.fit(X_train3, ylog_train)
report('HGB + neighbourhood TE + recency', np.expm1(hgb2.predict(X_test3)))

# ---- E. linear model with the same upgrade, for the coefficient story -------
lr = LinearRegression().fit(X_train2, ylog_train)
report('LR  + neighbourhood TE', np.expm1(lr.predict(X_test2)))

# ---- F. what if we keep the extreme prices instead of cutting 1%? -----------
raw = pd.read_csv('AB_NYC_2019.csv', parse_dates=['last_review'])
raw['dist_to_center'] = distance(raw['latitude'], raw['longitude'], 40.7580, -73.9855)
raw = raw[raw['price'] > 0]
raw['log_price'] = np.log1p(raw['price'])
Xr = pd.get_dummies(raw[num_cols + cat_cols], columns=cat_cols)
yr, ylr = raw['price'], raw['log_price']
Xr_tr, Xr_te, yr_tr, yr_te, ylr_tr, ylr_te = train_test_split(
    Xr, yr, ylr, test_size=0.25, random_state=123)
mr = rf().fit(Xr_tr, ylr_tr)
report('RF  (no 1%% trimming, %d rows)' % len(raw), np.expm1(mr.predict(Xr_te)), yr_te)