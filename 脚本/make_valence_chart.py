# -*- coding: utf-8 -*-
"""图8: 情感正负×强度 罗盘式散点(三期三色)
x: 负向 - 中性 - 正向;  y: 上强 - 中 - 下弱;  原点 = 中性×中
五级分数: 0中性→原点, 1弱负→左下, 2强负→左上, 3弱正→右下, 4强正→右上"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

rows = list(csv.DictReader(open("annotated_all.csv", newline="", encoding="utf-8-sig")))
PERIOD = {"传奇": "早", "秧歌": "中", "赤地之恋": "中",
          "半生缘": "晚", "小团圆": "晚", "雷峰塔": "晚", "同学少年都不贱": "晚"}
C = {"早": "#3B7DB8", "中": "#E0A24C", "晚": "#B23B3B"}
LAB = {"早": "早期", "中": "中期", "晚": "晚期"}

# 分数 → (正负x, 强度y): 原点=中性, 左上=强负, 左下=弱负, 右下=弱正, 右上=强正
MAPV = {0: (0.0, 0.0), 1: (-1.0, -1.0), 2: (-1.0, 1.0), 3: (1.0, -1.0), 4: (1.0, 1.0)}

rng = np.random.default_rng(2024)
data = {p: [] for p in ["早", "中", "晚"]}
for r in rows:
    x0, y0 = MAPV[int(r["score"])]
    data[PERIOD[r["work"]]].append((x0, y0))

fig, ax = plt.subplots(figsize=(8.6, 7.0), dpi=300)
for p in ["早", "中", "晚"]:
    pts = np.array(data[p])
    jx = pts[:, 0] + rng.uniform(-0.15, 0.15, len(pts))
    jy = pts[:, 1] + rng.uniform(-0.11, 0.11, len(pts))
    ax.scatter(jx, jy, s=13, c=C[p], alpha=0.35, edgecolors="none", label=f"{LAB[p]} (n={len(pts)})")

# 轴线穿过原点
ax.axvline(0, color="#CFC9BE", lw=1.1, zorder=0)
ax.axhline(0, color="#CFC9BE", lw=1.1, zorder=0)

# 四角与中心的方位标签
for txt, x, y, dx, dy in [
    ("强负面", -1, 1, -8, 10), ("弱负面", -1, -1, -8, -22),
    ("弱正面", 1, -1, 8, -22), ("强正面", 1, 1, 8, 10),
    ("中性·无情绪", 0, 0, 0, -30),
]:
    ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
    ax.text(x + dx * 0.012, y + dy * 0.012, txt, ha=ha, va="center",
            fontsize=11.5, color="#A8A296", style="italic", zorder=0)

ax.set_xlim(-1.55, 1.55)
ax.set_ylim(-1.62, 1.62)
ax.set_xticks([-1, 0, 1])
ax.set_xticklabels(["负向", "中性", "正向"], fontsize=12)
ax.set_yticks([-1, 0, 1])
ax.set_yticklabels(["弱", "中", "强"], fontsize=12)
ax.set_xlabel("情感正负", fontsize=12)
ax.set_ylabel("情感强度", fontsize=12)
ax.set_title("三个时期的情感『正负 × 强度』分布\n(每点=一段500字; 离哪个角近=该期该类情感越多)", fontsize=14, pad=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=10.5, frameon=True)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("图8_情感正负强度分布.png", bbox_inches="tight")
plt.close()
print("done 图8 v2")
