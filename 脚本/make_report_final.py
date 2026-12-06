# -*- coding: utf-8 -*-
"""报告用图 R1-R5(繁体标签, 300dpi)"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["font.sans-serif"] = ["PingFang TC", "PingFang SC", "Songti TC", "Hiragino Sans GB"]
plt.rcParams["axes.unicode_minus"] = False

rows = list(csv.DictReader(open("annotated_all.csv", newline="", encoding="utf-8-sig")))
TRAD_W = {"传奇": "傳奇", "半生缘": "半生緣", "秧歌": "秧歌", "赤地之恋": "赤地之戀",
          "小团圆": "小團圓", "雷峰塔": "雷峰塔", "同学少年都不贱": "同學少年都不賤"}
PERIOD = {"传奇": "早", "秧歌": "中", "赤地之恋": "中",
          "半生缘": "晚", "小团圆": "晚", "雷峰塔": "晚", "同学少年都不贱": "晚"}
S_LAB = ["中性", "弱負面", "強負面", "弱正面", "強正面"]
S_COL = ["#C9C9C9", "#EEAA66", "#B23B3B", "#6FA96F", "#2E6E3E"]
P_COL = {"早": "#3B7DB8", "中": "#E0A24C", "晚": "#B23B3B"}
CLASSES = ["早", "中", "晚"]

# ---------- R1 按作品计数 ----------
order = ["传奇", "秧歌", "赤地之恋", "半生缘", "小团圆", "雷峰塔", "同学少年都不贱"]
byw = defaultdict(lambda: defaultdict(int))
for r in rows:
    byw[r["work"]][int(r["score"])] += 1
fig, ax = plt.subplots(figsize=(10, 4.6), dpi=300)
left = [0.0] * len(order)
for s in range(5):
    vals = [byw[w][s] for w in order]
    ax.barh(range(len(order)), vals, left=left, color=S_COL[s], edgecolor="white", height=0.62, label=S_LAB[s])
    for i, v in enumerate(vals):
        if v >= 18:
            ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", fontsize=8.5,
                    color="white" if s in (2, 4) else "#333")
    left = [left[i] + vals[i] for i in range(len(order))]
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{TRAD_W[w]} (n={sum(byw[w].values())})" for w in order], fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("段落數", fontsize=10)
ax.set_title("張愛玲七部作品的情感分佈(0–4)", fontsize=14, pad=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", ncol=1, frameon=False, fontsize=9)
ax.set_xlim(0, max(left) * 1.02)
plt.tight_layout()
plt.savefig("圖/图R1_按作品情感分布.png", bbox_inches="tight")
plt.close()

# ---------- R2 按时期百分比 ----------
def agg(names):
    d = defaultdict(int); n = 0
    for r in rows:
        if r["work"] in names:
            d[int(r["score"])] += 1; n += 1
    return d, n
periods = [("早期  傳奇", ["传奇"]),
           ("中期  秧歌·赤地之戀", ["秧歌", "赤地之恋"]),
           ("晚期  半生緣·小團圓·雷峰塔·同學少年都不賤",
            ["半生缘", "小团圆", "雷峰塔", "同学少年都不贱"])]
fig, ax = plt.subplots(figsize=(10, 3.6), dpi=300)
for i, (pn, names) in enumerate(periods):
    d, n = agg(names)
    x = 0.0
    for s in range(5):
        pct = d[s] / n * 100
        ax.barh(i, pct, left=x, color=S_COL[s], edgecolor="white", height=0.6)
        if pct >= 3.5:
            ax.text(x + pct / 2, i, f"{pct:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if s in (2, 4) else "#333")
        x += pct
    ax.text(101.5, i, f"n={n}", va="center", fontsize=9, color="#555")
ax.set_yticks(range(3)); ax.set_yticklabels([p[0] for p in periods], fontsize=10)
ax.invert_yaxis(); ax.set_xlim(0, 112)
ax.set_xticks(range(0, 101, 20)); ax.set_xticklabels([f"{v}%" for v in range(0, 101, 20)], fontsize=9)
ax.set_xlabel("各情感等級占比", fontsize=10)
ax.set_title("張愛玲早·中·晚期情感分佈百分比", fontsize=14, pad=10)
ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=S_COL[s]) for s in range(5)]
ax.legend(handles, S_LAB, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig("圖/图R2_按时期百分比分布.png", bbox_inches="tight")
plt.close()

# ---------- R3 平均分±CI ----------
score = np.array([float(r["score"]) for r in rows])
plab = np.array([PERIOD[r["work"]] for r in rows])
rng = np.random.default_rng(7)
means, lo, hi = [], [], []
for p in CLASSES:
    v = score[plab == p]
    boots = [rng.choice(v, len(v), replace=True).mean() for _ in range(2000)]
    p2, p9 = np.percentile(boots, 2.5), np.percentile(boots, 97.5)
    means.append(v.mean()); lo.append(v.mean() - p2); hi.append(p9 - v.mean())
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
ax.bar([0, 1, 2], means, yerr=[lo, hi], capsize=6, color=[P_COL[p] for p in CLASSES], width=0.55, edgecolor="white")
for i, m in enumerate(means):
    ax.text(i, m + hi[i] + 0.06, f"{m:.2f}", ha="center", fontsize=12, fontweight="bold")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["早期\n(傳奇, n=220)", "中期\n(秧歌·赤地之戀, n=439)", "晚期\n(四部, n=1138)"], fontsize=11)
ax.set_ylabel("平均情感分 (0 中性 – 4 強正面)", fontsize=11)
ax.set_title("三個時期的平均情感分(95% 信賴區間)", fontsize=14, pad=10)
ax.set_ylim(0, max(np.array(means) + np.array(hi)) * 1.22)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("圖/图R6_三时期平均情感分.png", bbox_inches="tight")
plt.close()

# ---------- R4 混淆矩阵 ----------
cache = list(csv.DictReader(open("脚本/loo_predictions.csv", encoding="utf-8-sig")))
y = np.array([c["true"] for c in cache]); pred = np.array([c["pred"] for c in cache])
cm = np.zeros((3, 3))
for i in range(len(y)):
    cm[CLASSES.index(y[i]), CLASSES.index(pred[i])] += 1
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=300)
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{int(cm[i,j])}\n{cmn[i,j]*100:.1f}%", ha="center", va="center", fontsize=12,
                color="white" if cmn[i, j] > 0.55 else "#222", fontweight="bold" if i == j else "normal")
L = ["早期", "中期", "晚期"]
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(L, fontsize=12); ax.set_yticklabels(L, fontsize=12)
ax.set_xlabel("模型預測", fontsize=12); ax.set_ylabel("真實時期", fontsize=12)
ax.set_title("時期分類器混淆矩陣(單元留一驗證)", fontsize=14, pad=10)
plt.colorbar(im, ax=ax, fraction=0.046, label="行內占比")
plt.tight_layout()
plt.savefig("圖/图R4_混淆矩阵.png", bbox_inches="tight")
plt.close()

# ---------- R5 罗盘 ----------
MAPV = {0: (0.0, 0.0), 1: (-1.0, -1.0), 2: (-1.0, 1.0), 3: (1.0, -1.0), 4: (1.0, 1.0)}
rng = np.random.default_rng(2024)
data = {p: [] for p in CLASSES}
for r in rows:
    data[PERIOD[r["work"]]].append(MAPV[int(r["score"])])
PL = {"早": "早期", "中": "中期", "晚": "晚期"}
fig, ax = plt.subplots(figsize=(8.6, 7.0), dpi=300)
for p in CLASSES:
    pts = np.array(data[p])
    ax.scatter(pts[:, 0] + rng.uniform(-0.15, 0.15, len(pts)),
               pts[:, 1] + rng.uniform(-0.11, 0.11, len(pts)),
               s=13, c=P_COL[p], alpha=0.35, edgecolors="none", label=f"{PL[p]} (n={len(pts)})")
ax.axvline(0, color="#CFC9BE", lw=1.1, zorder=0); ax.axhline(0, color="#CFC9BE", lw=1.1, zorder=0)
for txt, x, y, dx, dy in [("強負面", -1, 1, -8, 10), ("弱負面", -1, -1, -8, -22),
                          ("弱正面", 1, -1, 8, -22), ("強正面", 1, 1, 8, 10), ("中性·無情緒", 0, 0, 0, -30)]:
    ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
    ax.text(x + dx * 0.012, y + dy * 0.012, txt, ha=ha, va="center", fontsize=11.5,
            color="#A8A296", style="italic", zorder=0)
ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.62, 1.62)
ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(["負向", "中性", "正向"], fontsize=12)
ax.set_yticks([-1, 0, 1]); ax.set_yticklabels(["弱", "中", "強"], fontsize=12)
ax.set_xlabel("情感正負", fontsize=12); ax.set_ylabel("情感強度", fontsize=12)
ax.set_title("三個時期的情感『正負 × 強度』分佈\n(每點=一段500字; 離哪個角近=該期該類情感越多)", fontsize=14, pad=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=10.5, frameon=True)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("圖/图R3_正负强度罗盘.png", bbox_inches="tight")
plt.close()
print("done R1-R5")
