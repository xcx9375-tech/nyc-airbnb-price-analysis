# Figures made for the slides: no titles, no axis clutter, large fonts.
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

df = pd.read_csv('clean_clustered.csv')

# ---------------------------------------------------------------- map
LAT0, LON0 = 40.70, -74.0
x = (df['longitude'] - LON0) * np.cos(np.radians(LAT0))
y = df['latitude'] - LAT0

fig, ax = plt.subplots(figsize=(6.0, 6.6), dpi=220)
sc = ax.scatter(x, y, c=df['price'], cmap='viridis', s=2.4, alpha=0.6,
                linewidths=0, norm=Normalize(vmin=50, vmax=450))
ax.set_aspect('equal')

# crop to the point cloud so the slide is not half empty space
xlo, xhi = np.percentile(x, [0.3, 99.7])
ylo, yhi = np.percentile(y, [0.3, 99.7])
ax.set_xlim(xlo - 0.004, xhi + 0.004)
ax.set_ylim(ylo - 0.004, yhi + 0.004)

ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)

cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01)
cbar.set_label('每晚价格（美元）', fontsize=13)
cbar.ax.tick_params(labelsize=11)
cbar.outline.set_visible(False)

plt.tight_layout(pad=0.2)
plt.savefig('figures/ppt_map.png', dpi=220, facecolor='white')
plt.close()
print('saved figures/ppt_map.png')

# ---------------------------------------------------------------- clusters
groups = [df.loc[df['cluster'] == c, 'price'].values for c in range(6)]
fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=200)

bp = ax.boxplot(groups, tick_labels=['群 %d' % c for c in range(6)],
                patch_artist=True, widths=0.55,
                medianprops=dict(color='#E4572E', linewidth=2.2),
                flierprops=dict(marker='o', markersize=2.5, alpha=0.3,
                                markerfacecolor='#12263A', markeredgecolor='none'),
                boxprops=dict(facecolor='white', edgecolor='#12263A', linewidth=1.3),
                whiskerprops=dict(color='#12263A', linewidth=1.2),
                capprops=dict(color='#12263A', linewidth=1.2))

bp['boxes'][5].set_edgecolor('#C0392B')
bp['boxes'][5].set_linewidth(3.2)
bp['boxes'][5].set_facecolor('#FDEDEC')
bp['medians'][5].set_color('#C0392B')

ax.set_ylabel('每晚价格（美元）', fontsize=15)
ax.set_ylim(0, 830)
ax.tick_params(labelsize=14)
ax.grid(axis='y', alpha=0.22)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig('figures/ppt_fig9.png', dpi=200, facecolor='white')
print('saved figures/ppt_fig9.png')