# -*- coding: utf-8 -*-
"""张爱玲情感标注:两张报告用图(300dpi)"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

rows = list(csv.DictReader(open("annotated_all.csv", newline="", encoding="utf-8-sig")))

SCORE_LABEL = ["中性", "弱负面", "强负面", "弱正面", "强正面"]
COLORS = ["#C9C9C9", "#EEAA66", "#B23B3B", "#6FA96F", "#2E6E3E"]

# ---------- 时期分组(按作品) ----------
EARLY = ["传奇"]
MID = ["秧歌", "赤地之恋"]
LATE = ["半生缘", "小团圆", "雷峰塔", "同学少年都不贱"]

# ---------- 图1: 按作品 计数堆叠横条 ----------
order = EARLY + MID + LATE
by_work = defaultdict(lambda: defaultdict(int))
for r in rows:
    by_work[r["work"]][int(r["score"])] += 1

fig, ax = plt.subplots(figsize=(10, 4.6), dpi=300)
ys = range(len(order))
left = [0.0] * len(order)
for s in range(5):
    vals = [by_work[w][s] for w in order]
    ax.barh(ys, vals, left=left, color=COLORS[s], edgecolor="white",
            height=0.62, label=SCORE_LABEL[s])
    for i, v in enumerate(vals):
        if v >= 18:  # 太窄的段不标数
            seg_color = COLORS[s]
            tcolor = "white" if s in (2, 4) else "#333333"
            ax.text(left[i] + v / 2, i, str(v), ha="center", va="center",
                    fontsize=8.5, color=tcolor)
    left = [left[i] + vals[i] for i in range(len(order))]
ax.set_yticks(list(ys))
labels_y = ["%s (n=%d)" % (w, sum(by_work[w].values())) for w in order]
ax.set_yticklabels(labels_y, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("段落数", fontsize=10)
ax.set_title("张爱玲七部作品的情感分布(0–4)", fontsize=14, pad=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", ncol=1, frameon=False, fontsize=9)
ax.set_xlim(0, max(left) * 1.02)
plt.tight_layout()
plt.savefig("图1_按作品情感分布.png", bbox_inches="tight")
plt.close()

# ---------- 图2: 按时期 百分比堆叠横条 ----------
def agg(names):
    d = defaultdict(int)
    n = 0
    for r in rows:
        if r["work"] in names:
            d[int(r["score"])] += 1
            n += 1
    return d, n

periods = [("早期  传奇", EARLY), ("中期  秧歌·赤地之恋", MID), ("晚期  半生缘·小团圆·雷峰塔·同学少年都不贱", LATE)]

fig, ax = plt.subplots(figsize=(10, 3.6), dpi=300)
for i, (pname, names) in enumerate(periods):
    d, n = agg(names)
    x = 0.0
    for s in range(5):
        pct = d[s] / n * 100
        ax.barh(i, pct, left=x, color=COLORS[s], edgecolor="white", height=0.6)
        if pct >= 3.5:
            tcolor = "white" if s in (2, 4) else "#333333"
            ax.text(x + pct / 2, i, "%.1f%%" % pct, ha="center", va="center",
                    fontsize=9, color=tcolor)
        x += pct
    ax.text(101.5, i, "n=%d" % n, va="center", fontsize=9, color="#555555")
ax.set_yticks(range(len(periods)))
ax.set_yticklabels([p[0] for p in periods], fontsize=10)
ax.invert_yaxis()
ax.set_xlim(0, 112)
ax.set_xticks(range(0, 101, 20))
ax.set_xticklabels(["%d%%" % v for v in range(0, 101, 20)], fontsize=9)
ax.set_xlabel("各情感等级占比", fontsize=10)
ax.set_title("张爱玲早·中·晚期情感分布百分比", fontsize=14, pad=10)
ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[s]) for s in range(5)]
ax.legend(handles, SCORE_LABEL, loc="upper center", bbox_to_anchor=(0.5, -0.16),
          ncol=5, frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig("图2_按时期百分比分布.png", bbox_inches="tight")
plt.close()
print("done")
