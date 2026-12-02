r"""
================================================================================
文件说明：这个项目到底做了什么（逐行注释版）
================================================================================

这是一份「教学用」的合并版代码：把你项目里的 03_clean.py → 04_eda.py →
05_model.py → 06_cluster.py 四个脚本，按真实执行顺序串成一个文件，并且几乎
每一行都写了中文注释。

它不是替代品，原件还在。区别是：
    04_eda.py 等四个文件 = 你要交给老师 / 传到 GitHub 的正式代码（英文注释）
    这个文件          = 你自己读懂用的（中文注释，可以随便改，不用交）

怎么用：
    1. 从上往下读，遇到不懂的名词先看注释；
    2. 读一段，就把这一段复制到 Jupyter / PyCharm 里跑一下，看输出了什么；
    3. 全部跑完约 1~2 分钟。

运行方法（Windows，在项目文件夹里打开终端）：
    D:\xxc\Apps\venvs\assignment\Scripts\python.exe 代码详解.py

读完你应该能回答：
    - 数据长什么样，为什么删掉那 485 行？
    - 什么叫「基线」，为什么必须先有一个基线？
    - 为什么要把价格取 log？为什么取完 log 误差反而没有全部变好？
    - 为什么随机森林比线性回归好？好在哪、差在哪？
    - 为什么聚类时不用价格？k=6 是怎么选出来的？
    - 最后那个 R²=0.50 是差还是好？
"""

# ==============================================================================
# 第 0 部分：导入工具
# ==============================================================================
# Python 本身不会算回归、不会画图，要借用别人写好的「库」。
# import 就是把库拿进来，后面用 pd.xxx / np.xxx / plt.xxx 来调用。

import os                                    # 处理文件路径（这里只用了 makedirs）
import pandas as pd                          # 表格处理：读 csv、筛选行、groupby
import numpy as np                           # 数值计算：开方、对数、数组
import matplotlib.pyplot as plt              # 画图（这份文件里不画，正式脚本里画）

from sklearn.model_selection import train_test_split, cross_val_score, KFold
#   train_test_split : 把数据切成「训练集」和「测试集」
#   cross_val_score  : 交叉验证，检查模型是不是碰巧在那一次切分上表现好
#   KFold            : 指定交叉验证怎么切（这里切 5 份）

from sklearn.linear_model import LinearRegression, Ridge
#   LinearRegression : 普通线性回归，就是 y = w0 + w1*x1 + w2*x2 + ...
#   Ridge            : 带「惩罚项」的线性回归，防止系数为了拟合噪声而变得过大

from sklearn.ensemble import RandomForestRegressor
#   RandomForestRegressor : 随机森林。它训练很多棵决策树，每棵树只看一部分
#                           数据、一部分特征，最后把预测结果平均。它能捕捉
#                           「非线性」和「特征之间的相互作用」，线性回归不能。

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
#   mean_absolute_error  (MAE)  : 平均绝对误差 = 平均「预测值离真实值差多少美元」
#                                 好理解，就是「平均猜错几块钱」
#   mean_squared_error   (MSE)  : 平均平方误差，注意它算完是「平方美元」，没意义
#   r2_score             (R²)   : 决定系数，1 = 完美，0 = 跟「永远猜平均值」一样，
#                                 负数 = 还不如直接猜平均值

from sklearn.preprocessing import StandardScaler
#   StandardScaler : 标准化。把每一列变成「均值 0、标准差 1」，
#                    这样 40.7 这种纬度和 365 这种天数才能放在一起比大小。

from sklearn.cluster import KMeans
#   KMeans : K 均值聚类。把点分成 k 堆，使每一堆内部尽量紧凑。

from sklearn.decomposition import PCA
#   PCA : 主成分分析。把 7 维的数据压成 2 维，只为了画图能看见。

from sklearn.metrics import silhouette_score
#   silhouette_score : 轮廓系数，衡量「分得干不干净」，范围 -1 到 1，越大越好。
#                      它不需要真实标签，所以可以用来自动选 k。

np.random.seed(123)          # 固定随机数种子。随机森林、KMeans 里有随机成分，
                             # 固定种子 = 每次跑出来的结果都一样，报告才能复现。


# ==============================================================================
# 第 1 部分：读数据
# ==============================================================================
# read_csv 把 csv 文件读成一个 DataFrame（可以理解成「Excel 里的一张表」）。
# 分隔符是逗号，编码是 UTF-8。parse_dates 告诉 pandas：last_review 这一列
# 是日期，请直接解析成日期类型，不要当字符串。

df = pd.read_csv('AB_NYC_2019.csv', parse_dates=['last_review'])

n_rows_original = len(df)                              # 原始行数，先存着，最后要对比
print('原始数据：%d 行 × %d 列' % (df.shape[0], df.shape[1]))
#   df.shape 返回 (行数, 列数)，df.shape[0] 是行，df.shape[1] 是列。

print('列名：', list(df.columns))                      # 把所有列名打出来看看
print('前 3 行：')
print(df.head(3))                                      # head(n) 看前 n 行


# ==============================================================================
# 第 2 部分：清洗（报告里的 Data Preprocessing 一节就写这 5 步）
# ==============================================================================
# 清洗的原则：每一步都要能说出「为什么删」，而且要把删了多少行记下来。
# 老师看的不是「你删了」，而是「你知道为什么删」。

# ---- 第 1 步：删掉价格为 0 的房源 -------------------------------------------
# 一晚 0 美元在真实世界里不存在，这些是发布者没填价格造成的记录错误。
n_before = len(df)                                     # 删之前有多少行
df = df[df['price'] > 0]
#   df['price'] > 0       是一个「布尔序列」，每行一个 True/False
#   df[布尔序列]          只保留 True 的那些行
n_step1 = n_before - len(df)
print('第 1 步 删掉 price == 0        ：-%d 行，剩 %d 行' % (n_step1, len(df)))

# ---- 第 2 步：删掉最贵的 1% --------------------------------------------------
# 价格长尾很严重（最高 10000 美元），几个极端值会把 MAE / RMSE 拉爆，
# 让模型看起来比实际差很多。经验做法：掐掉 99% 分位以上的。
limit = df['price'].quantile(0.99)                     # 99% 分位数，结果约 799
n_before = len(df)
df = df[df['price'] <= limit]                          # 只保留不超过这个值的行
n_step2 = n_before - len(df)
print('第 2 步 删掉 price > %.0f       ：-%d 行，剩 %d 行' % (limit, n_step2, len(df)))

# ---- 第 3 步：reviews_per_month 的空值填 0 -----------------------------------
# 有约 1 万条房源从来没被评价过，pandas 会用 NaN（空值）表示。
# NaN 会让模型直接报错，所以要处理。而这些房源的「每月评论数」其实是 0，
# 不是「不知道」，所以填 0 是对的，不是拍脑袋。
n_missing = df['reviews_per_month'].isna().sum()       # isna() 找出空值，.sum() 数个数
df['reviews_per_month'] = df['reviews_per_month'].fillna(0)   # 把 NaN 换成 0
print('第 3 步 reviews_per_month 填 0 ：%d 个 NaN 被替换' % n_missing)

# ---- 第 4 步：把日期列从字符串转成日期 ---------------------------------------
# csv 里日期是 "2019-05-21" 这样的文本，不能比较大小、不能算间隔。
# astype 之后才能做「距今天数」这类计算。
df['last_review'] = pd.to_datetime(df['last_review'])
print('第 4 步 last_review 转日期     ：类型变成 %s' % df['last_review'].dtype)

# ---- 第 5 步：新增 log_price --------------------------------------------------
# log1p(x) = log(1 + x)。加 1 是因为 log(0) 没有定义，而价格有可能很小。
# 为什么要取 log：价格分布右偏（一堆 50-150 的，少数 800 的），
# 取 log 后分布更接近钟形，线性回归的假设（误差大致对称）更容易满足。
df['log_price'] = np.log1p(df['price'])
print('第 5 步 新增 log_price         ：现在有 %d 列' % df.shape[1])

# ---- 保存 --------------------------------------------------------------------
df.to_csv('clean.csv', index=False)                    # index=False：不把行号写进文件
print('已保存 clean.csv：%d 行 × %d 列（保留了原始的 %.1f%%）'
      % (df.shape[0], df.shape[1], 100.0 * df.shape[0] / n_rows_original))


# ==============================================================================
# 第 3 部分：先看一眼数据（EDA 的核心数字）
# ==============================================================================
# EDA = Exploratory Data Analysis，探索性数据分析。
# 目的不是「画得好看」，而是「找出一句能写进报告的结论」。

print('\n--- 价格分布 ---')
print('均值 %.2f  中位数 %.0f  标准差 %.2f  最小 %d  最大 %d'
      % (df['price'].mean(), df['price'].median(),
         df['price'].std(), df['price'].min(), df['price'].max()))
# 均值 137.58 远大于中位数 105 —— 这就是「右偏」的直接证据。报告里就写这句。

print('\n--- 按行政区看中位价 ---')
for g in ['Manhattan', 'Brooklyn', 'Queens', 'Bronx', 'Staten Island']:
    part = df[df['neighbourhood_group'] == g]           # 只取这个区的行
    print('  %-14s 中位价 %6.1f   房源数 %5d   占比 %4.1f%%'
          % (g, part['price'].median(), len(part), 100.0 * len(part) / len(df)))

print('\n--- 按房型看中位价 ---')
for r in ['Entire home/apt', 'Private room', 'Shared room']:
    part = df[df['room_type'] == r]
    print('  %-16s 中位价 %6.1f   房源数 %5d   占比 %4.1f%%'
          % (r, part['price'].median(), len(part), 100.0 * len(part) / len(df)))

print('\n--- 和 price 相关性最强的几个数值列 ---')
num_for_corr = ['minimum_nights', 'number_of_reviews', 'reviews_per_month',
                'calculated_host_listings_count', 'availability_365',
                'latitude', 'longitude']
corr = df[num_for_corr + ['price']].corr()['price'].drop('price')   # 只看与 price 的相关
corr = corr.reindex(corr.abs().sort_values(ascending=False).index)  # 按绝对值排序
for name, value in corr.items():
    print('  %-32s %+.3f' % (name, value))
# 结论可以直接写：价格和「位置」相关最强（经度 -0.27），和「评论数」几乎无关。
# 这句话就是我们项目的核心发现，后面建模只是把它变成更精确的数字。


# ==============================================================================
# 第 4 部分：造一个新特征 —— 到市中心的距离
# ==============================================================================
# 原始数据只有 latitude / longitude 两个数字，模型看不懂「这是市中心吗」。
# 所以我们自己算一个「到时代广场的直线距离」，直接喂给模型。
# 这叫特征工程（feature engineering）——用原始列造出更有信息量的列。

def distance(lat1, lon1, lat2, lon2):
    """粗略的球面距离（等距圆柱近似），对一个城市够用了。"""
    dx = (lon1 - lon2) * 111.0 * np.cos(np.radians(lat1))
    #   111 km 是 1 个纬度对应的距离；经度方向要乘 cos(纬度) 修正，
    #   因为在纽约这种高纬度地区，1 度经度没有 111 km 那么长。
    dy = (lat1 - lat2) * 111.0                     # 南北方向：1 度 = 111 km
    return np.sqrt(dx ** 2 + dy ** 2)              # 勾股定理

df['dist_to_center'] = distance(df['latitude'], df['longitude'], 40.7580, -73.9855)
#                                                        ↑        ↑
#                                              时代广场的纬度  经度
print('\n到时代广场的距离：最近 %.2f km，中位 %.2f km，最远 %.2f km'
      % (df['dist_to_center'].min(), df['dist_to_center'].median(),
         df['dist_to_center'].max()))


# ==============================================================================
# 第 5 部分：准备建模用的 X 和 y
# ==============================================================================
# 机器学习里的固定说法：
#   X（大写）= 特征，也就是「输入」，是一张表，每行一个样本、每列一个特征
#   y（小写）= 标签，也就是「要预测的东西」，这里就是价格

num_cols = ['latitude', 'longitude', 'dist_to_center', 'minimum_nights',
            'number_of_reviews', 'reviews_per_month',
            'calculated_host_listings_count', 'availability_365']
#   这 8 列本身就是数字，可以直接用。

cat_cols = ['room_type', 'neighbourhood_group']
#   这两列是文字（"Entire home/apt"、"Manhattan"），模型不认识文字，
#   必须转成 0/1 的列，这个操作叫 one-hot encoding（独热编码）。

X = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols)
#   get_dummies 会把 room_type 一列拆成 3 列（整租 / 单间 / 合租），
#   是的那列写 1，不是的写 0。所以特征从 10 列变成 16 列。
y = df['price']                                   # 真实价格，用来算误差
y_log = df['log_price']                           # 取过 log 的价格，用来训练

print('\n特征数量：%d' % X.shape[1])
print('特征名：', list(X.columns))

# ---- 切分训练集 / 测试集 ------------------------------------------------------
# 为什么要切？如果拿全部数据训练、再拿同一批数据考试，模型只要背答案就能满分，
# 毫无意义。所以留 25% 的数据「藏起来」，只在最后考一次。
# random_state=123 保证每次切出来是同一批，结果可复现。
X_train, X_test, y_train, y_test, ylog_train, ylog_test = train_test_split(
    X, y, y_log, test_size=0.25, random_state=123)

print('训练集 %d 行，测试集 %d 行' % (len(X_train), len(X_test)))


# ==============================================================================
# 第 6 部分：先立一个「基线」
# ==============================================================================
# 基线 = 最笨的模型。这里用「永远猜训练集的中位数」。
# 为什么必须有：不然你说「我的模型 MAE 是 47」，老师会问「47 是好还是不好？」
# 有了基线 69，你就有了参照：「比瞎猜少错 22 美元」。

baseline = y_train.median()                            # 训练集价格的中位数，约 105
pred_base = np.full(len(y_test), baseline)             # 造一个全是 105 的数组
base_mae = mean_absolute_error(y_test, pred_base)      # 平均猜错多少美元
base_rmse = np.sqrt(mean_squared_error(y_test, pred_base))
#   RMSE = 均方误差开根号。为什么要开根号？因为平方后的单位是「美元的平方」，
#   开回来才是美元，才能和 MAE 比。RMSE 对大误差更敏感（先平方，大误差被放大）。
base_r2 = r2_score(y_test, pred_base)
#   注意：基线的 R² 是负数（-0.098），因为「永远猜中位数」连「永远猜平均值」
#   都不如。这是正常的，也说明 R²=0 的参照系是「猜平均值」而不是「猜中位数」。

print('\n基线（永远猜中位数 %.0f）：MAE %.2f | RMSE %.2f | R2 %.3f'
      % (baseline, base_mae, base_rmse, base_r2))


# ==============================================================================
# 第 7 部分：四个模型
# ==============================================================================

# ---- 模型 1：线性回归，直接预测价格 ------------------------------------------
# .fit(X_train, y_train) 是「学习」：找出让训练集误差最小的那组系数
# .predict(X_test)       是「考试」：用学到的系数去算测试集的预测值
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
print('\n模型 1 线性回归（直接预测价格）：MAE %.2f | RMSE %.2f | R2 %.3f'
      % (mean_absolute_error(y_test, pred_lr),
         np.sqrt(mean_squared_error(y_test, pred_lr)),
         r2_score(y_test, pred_lr)))

# ---- 模型 2：线性回归，预测 log(价格)，再换回美元 -----------------------------
# 为什么先在 log 尺度上训练：log 之后分布更正，模型更容易拟合。
# 但交作业要的是美元，所以预测完要「换回来」：expm1 是 log1p 的逆运算。
lr_log = LinearRegression()
lr_log.fit(X_train, ylog_train)                        # 注意这里喂的是 ylog_train
pred_log = np.expm1(lr_log.predict(X_test))            # 换回美元
pred_log = np.clip(pred_log, 0, None)                  # 负价格没意义，截到 0
print('模型 2 线性回归（log 价格）    ：MAE %.2f | RMSE %.2f | R2 %.3f'
      % (mean_absolute_error(y_test, pred_log),
         np.sqrt(mean_squared_error(y_test, pred_log)),
         r2_score(y_test, pred_log)))

# ---- 模型 3：Ridge，同样是 log 价格 ------------------------------------------
# Ridge 和普通线性回归几乎一样，只是给系数加了一个「别太大」的惩罚。
# 在特征之间高度相关时（比如 latitude 和 dist_to_center 天然相关），
# 普通线性回归的系数会乱跳，Ridge 会把它们压稳。
ridge = Ridge(alpha=1.0)                               # alpha 越大，惩罚越重
ridge.fit(X_train, ylog_train)
pred_ridge = np.clip(np.expm1(ridge.predict(X_test)), 0, None)
print('模型 3 Ridge（log 价格）       ：MAE %.2f | RMSE %.2f | R2 %.3f'
      % (mean_absolute_error(y_test, pred_ridge),
         np.sqrt(mean_squared_error(y_test, pred_ridge)),
         r2_score(y_test, pred_ridge)))

# ---- 模型 4：随机森林 --------------------------------------------------------
# 200 棵树，每棵树只看一部分数据、随机挑一部分特征，最后取平均。
# min_samples_leaf=5：每个叶子节点至少 5 个样本，防止树长太深、死记硬背。
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                           random_state=123, n_jobs=-1)   # n_jobs=-1 用满所有 CPU
rf.fit(X_train, ylog_train)
pred_rf = np.clip(np.expm1(rf.predict(X_test)), 0, None)
print('模型 4 随机森林（log 价格）    ：MAE %.2f | RMSE %.2f | R2 %.3f'
      % (mean_absolute_error(y_test, pred_rf),
         np.sqrt(mean_squared_error(y_test, pred_rf)),
         r2_score(y_test, pred_rf)))

# ---- 汇总表（报告里就放这张）--------------------------------------------------
# 小工具：中文在终端里占 2 个字宽，用 %-34s 会算错，所以自己数一下宽度。
def pad(text, width):
    """按「显示宽度」向右补空格：一个汉字算 2 格。"""
    real = sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)
    return text + ' ' * max(0, width - real)


def rpad(text, width):
    """按「显示宽度」向左补空格（右对齐）。"""
    real = sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)
    return ' ' * max(0, width - real) + text

print('\n' + '=' * 62)
print(pad('模型', 34) + '%8s %8s %7s' % ('MAE', 'RMSE', 'R2'))
print('-' * 62)
rows = [
    ('基线（中位数）', base_mae, base_rmse, base_r2),
    ('线性回归, price', mean_absolute_error(y_test, pred_lr),
     np.sqrt(mean_squared_error(y_test, pred_lr)), r2_score(y_test, pred_lr)),
    ('线性回归, log_price', mean_absolute_error(y_test, pred_log),
     np.sqrt(mean_squared_error(y_test, pred_log)), r2_score(y_test, pred_log)),
    ('Ridge, log_price', mean_absolute_error(y_test, pred_ridge),
     np.sqrt(mean_squared_error(y_test, pred_ridge)), r2_score(y_test, pred_ridge)),
    ('随机森林, log_price', mean_absolute_error(y_test, pred_rf),
     np.sqrt(mean_squared_error(y_test, pred_rf)), r2_score(y_test, pred_rf)),
]
for name, mae, rmse, r2 in rows:
    print(pad(name, 34) + '%8.2f %8.2f %7.3f' % (mae, rmse, r2))
print('=' * 62)


# ==============================================================================
# 第 8 部分：哪个特征最重要？（两种模型给两种答案，都要讲）
# ==============================================================================

# ---- 8.1 线性回归的系数：必须先标准化 ----------------------------------------
# 直接看系数会误读：latitude 的取值范围只有 40.5~40.9，所以它「每增加 1 度」
# 对应的系数会大得离谱，但那 1 度永远不会发生。
# 标准化之后，每个系数都表示「这个特征增加 1 个标准差，log 价格变多少」，
# 这样才能横向比较谁更重要。
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)              # 训练集上算均值/标准差
X_test_s = scaler.transform(X_test)                    # 测试集用同一套参数（不能重算！）

lr_std = LinearRegression()
lr_std.fit(X_train_s, ylog_train)
print('\n标准化之后，测试集 MAE 是 %.2f（应该和模型 2 一样）'
      % mean_absolute_error(y_test, np.clip(np.expm1(lr_std.predict(X_test_s)), 0, None)))

coef = pd.Series(lr_std.coef_, index=X.columns)        # 把系数和特征名配对
coef = coef.sort_values(key=abs, ascending=False)      # 按绝对值从大到小排
print('标准化系数（log 尺度，按绝对值排序）：')
for name, value in coef.items():
    print('  %-34s %+.4f' % (name, value))

# 系数怎么翻译成「百分之多少」：log 尺度上 +0.1965 意味着价格乘 e^0.1965，
# 也就是涨了 (e^0.1965 - 1) × 100% ≈ 21.7%。
print('翻译成百分比：')
for name, value in list(coef.items())[:3]:
    print('  %s：exp(%.3f) - 1 = %+.1f%%' % (name, value, 100 * (np.exp(value) - 1)))

# ---- 8.2 随机森林的特征重要性 ------------------------------------------------
# 随机森林不给「正负号」，只给「这个特征被用来分裂时，一共减少了多少误差」。
# 它衡量的是「有用程度」，不是「方向」。
print('\n随机森林特征重要性（前 10）：')
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
for name, value in imp.head(10).items():
    print('  %-34s %.3f' % (name, value))
# 注意两者结论一致：房型（整套）和位置（距离/经纬度）最重要，评论数几乎为 0。
# 这就是「两个方法互相印证」，报告里这样写最有说服力。


# ==============================================================================
# 第 9 部分：这个结果稳不稳？（交叉验证）
# ==============================================================================
# 上面所有数字都来自「一次」随机切分。万一这次运气好呢？
# 交叉验证：把训练集切成 5 份，轮流拿 4 份训练、1 份考试，做 5 次取平均。
# 如果 5 次结果都差不多（标准差很小），说明模型稳定，不是碰运气。

kf = KFold(n_splits=5, shuffle=True, random_state=123)
cv_mae = -cross_val_score(lr_log, X_train, ylog_train, cv=kf,
                          scoring='neg_mean_absolute_error')
#   注意前面的负号：sklearn 的约定是「分数越大越好」，所以误差类指标会返回负数，
#   取负号才是真正的 MAE。这是个坑，很多人忘了加。
print('\n5 折交叉验证（log 尺度的 MAE）：')
print('  各折：%s' % np.round(cv_mae, 4).tolist())
print('  均值 %.4f | 标准差 %.4f' % (cv_mae.mean(), cv_mae.std()))


# ==============================================================================
# 第 10 部分：聚类 —— 换个问法
# ==============================================================================
# 前面的回归问的是「什么决定价格」。聚类问的是另一个问题：
# 「这些房源是不是同一类东西？」如果它们分成几类，而每类价格不同，
# 那说明「价格」这个东西本身就不是一个平均数能概括的。
#
# 最重要的一条：聚类时故意不用 price。
# 如果用了价格，聚出来的必然是「便宜/中等/贵」三堆，等于什么都没发现。
# 我们只用「房源的属性」来分组，然后回头看看每组的真实价格是多少。

cluster_cols = ['latitude', 'longitude', 'dist_to_center', 'availability_365',
                'minimum_nights', 'number_of_reviews', 'calculated_host_listings_count']
Xc = df[cluster_cols].values                           # .values 取纯数字矩阵
Xc_scaled = StandardScaler().fit_transform(Xc)         # 不标准化的话，纬度会主导一切
print('\n聚类用 %d 个特征，%d 条房源' % (len(cluster_cols), len(Xc)))

# ---- 10.1 选 k ---------------------------------------------------------------
# 两种指标一起看：
#   inertia（惯性）：每个点到所属中心的距离平方和，越小越紧凑，但 k 越大它必然越小，
#                    所以只看它没用，要看「拐点」。
#   silhouette（轮廓系数）：既看「离自己人近不近」，也看「离别人远不远」，
#                    不依赖 k 的个数，更适合比较不同的 k。
ks = range(2, 11)
inertia, silhouette = [], []

for k in ks:
    km = KMeans(n_clusters=k, random_state=123, n_init=10)  # n_init=10：换 10 次初始点取最好
    labels = km.fit_predict(Xc_scaled)
    inertia.append(km.inertia_)
    silhouette.append(silhouette_score(Xc_scaled, labels,
                                       sample_size=5000, random_state=123))
    #   sample_size=5000：只抽 5000 个点算轮廓系数，全算 4.8 万个太慢。
    print('k = %2d   inertia = %12.1f   silhouette = %.4f'
          % (k, km.inertia_, silhouette[-1]))

# 轮廓系数在 k=7 时是 0.2817，在 k=10 时是 0.2824（最高），两者只差 0.0007。
# 0.0007 算不算「真的好一点」？要跟噪声比才知道。
# 噪声从哪来：silhouette_score 只抽了 5000 个点算，换一批点，分数就会飘。
# 所以下面同一个 k 用三个不同的抽样种子各算一次，看它飘多少。
def score_with_seeds(k):
    km = KMeans(n_clusters=k, random_state=123, n_init=10).fit(Xc_scaled)
    return [silhouette_score(Xc_scaled, km.labels_,
                             sample_size=5000, random_state=s)
            for s in (1, 2, 3)]

noise = 0.0
for k in (6, 7, 10):
    vals = score_with_seeds(k)
    spread = max(vals) - min(vals)                     # 三个种子的最大差 = 噪声大小
    noise = max(noise, spread)
    print('k = %2d : %s  极差 %.4f' % (k, ['%.4f' % v for v in vals], spread))

# 实测噪声约 0.004，是「k=7 到 k=10 那 0.0007 差距」的 5 倍多。
# 结论：k=10 并不真的比 k=7 好；而从 k=6 开始，所有分数都落在噪声带里，
# 也就是说曲线从 k=6 开始进入「平台区」。
# 报告取平台区的起点 k=6，理由不是「为了好讲」，而是：
#   k=7 比 k=6 多出来的那一群只有 121 套（占 0.2%）、最少住 240 晚，
#   它只是长租市场里的极端子群，不构成一个独立市场。
chosen_k = 6
print('规则：取轮廓系数进入平台区的起点（k>=6 的分数都在噪声范围内）')
print('      选 k = %d' % chosen_k)

# ---- 10.2 用选定的 k 重新聚一次 ----------------------------------------------
km = KMeans(n_clusters=chosen_k, random_state=123, n_init=10)
df['cluster'] = km.fit_predict(Xc_scaled)              # 把每行的群号写进表里

print('每个群的大小：')
for c, n in df['cluster'].value_counts().sort_index().items():
    print('  群 %d：%5d 套（%.1f%%）' % (c, n, 100.0 * n / len(df)))

# ---- 10.3 把 7 维压成 2 维画出来 ---------------------------------------------
# 人眼只能看 2 维，7 维的东西画不出来。PCA 找两个「最能区分数据」的方向，
# 把点投影上去。解释度 43.6% 的意思是：这两张图保留了原始信息的一小半，
# 够看个大概，但不能当精确依据。
pca = PCA(n_components=2, random_state=123)
coords = pca.fit_transform(Xc_scaled)
print('PCA 两个主成分解释了 %.1f%% 的方差' % (100 * pca.explained_variance_ratio_.sum()))

# ---- 10.4 描述每个群（这才是结论）--------------------------------------------
print('\n' + '=' * 100)
print(pad('群', 8) + rpad('n', 6) + rpad('均价', 8) + rpad('中位价', 8) +
      rpad('最少住', 9) + rpad('可租天数', 10) + rpad('主区', 16) + rpad('主房型', 16))
print('-' * 100)
for c in range(chosen_k):
    part = df[df['cluster'] == c]                      # 取出这个群的所有行
    top_borough = part['neighbourhood_group'].value_counts().index[0]  # 出现最多的区
    top_room = part['room_type'].value_counts().index[0]               # 出现最多的房型
    print(pad('群 %d' % c, 8) + '%6d %8.1f %8.0f %9.1f %10.0f %-16s %-16s'
          % (len(part), part['price'].mean(), part['price'].median(),
             part['minimum_nights'].median(), part['availability_365'].median(),
             top_borough, top_room))
print('=' * 100)

# ---- 10.5 结论 ---------------------------------------------------------------
print("""
怎么读这张表（汇报时就说这段）：

  群 0-4 的中位价在 70~132 美元之间，彼此的区别主要是「房型」和「离市中心多远」，
  这五个群其实印证了前面回归的结论：价格 = 租什么 + 在哪。

  但群 5 不一样：只有 559 套（1.2%），99.6% 在曼哈顿，最短住 29 晚，
  中位价 252 美元。最短住 29 晚意味着它根本不是日租房，是月租。
  也就是说，「平均房源」这个概念在这个数据集里是不存在的——
  每 87 套里就有 1 套遵循完全不同的定价逻辑。

  这句话就是整个项目的落点：如果只报一个平均误差（MAE 47 美元），
  你就把这个小市场藏起来了。
""")

df.to_csv('clean_clustered.csv', index=False)          # 保存带群号的结果
print('已保存 clean_clustered.csv')


# ==============================================================================
# 第 11 部分：汇报时必须能自己说出来的 6 句话
# ==============================================================================
# 代码看懂不等于能讲。下面这 6 句是整条逻辑链，练到能不看稿说出来，
# 4 分半的汇报就稳了。
#
# 1. 【问题】纽约 4.8 万套房源，一晚价格从 10 美元到 799 美元，什么在决定它？
# 2. 【方法】我先立一个基线（永远猜中位数，平均错 69 美元），
#    再用线性回归和随机森林去比，看能不能比基线更好。
# 3. 【结果】最好的模型（随机森林）平均错 42 美元，比基线少错 27 美元，R² 0.50。
# 4. 【解释】标准化之后看系数：整套房比合租房贵 22%，离市中心近一个标准差贵 15%，
#    评论数几乎没有影响——口碑不决定价格，位置和房型决定。
# 5. 【局限】R² 只有 0.50，因为数据里有房子、没有房子里面（面积、装修、卧室数）。
#    这半方差是数据本身缺的，不是模型不行。
# 6. 【反转】所以我换了个问法做聚类：结果发现有 559 套根本不是日租房，是月租。
#    「平均房源」不存在。