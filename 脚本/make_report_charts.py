# -*- coding: utf-8 -*-
"""报告图3-6: 情感均值/混淆矩阵/概率散点/单元命中率"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

rows = list(csv.DictReader(open("annotated_all.csv", newline="", encoding="utf-8-sig")))
PERIOD = {"传奇": "早", "秧歌": "中", "赤地之恋": "中",
          "半生缘": "晚", "小团圆": "晚", "雷峰塔": "晚", "同学少年都不贱": "晚"}
C = {"早": "#3B7DB8", "中": "#E0A24C", "晚": "#B23B3B"}
CLASSES = ["早", "中", "晚"]
unit = np.array([("传奇·" + r["sub"]) if r["work"] == "传奇" else r["work"] for r in rows])
y = np.array([PERIOD[r["work"]] for r in rows])
score = np.array([float(r["score"]) for r in rows])

# ---------- LOO 预测缓存 ----------
if os.path.exists("loo_predictions.csv"):
    cache = list(csv.DictReader(open("脚本/loo_predictions.csv", encoding="utf-8-sig")))
    pred = np.array([c["pred"] for c in cache])
    probs = np.array([[float(c["p_early"]), float(c["p_mid"]), float(c["p_late"])] for c in cache])
else:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.feature_selection import SelectKBest, chi2
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    K = 30000
    corpus = list(csv.DictReader(open("passages.csv", newline="", encoding="utf-8-sig")))
    NAMES = ["白流苏","范柳原","葛薇龙","曹七巧","姜季泽","王娇蕊","佟振保","聂传庆","言丹朱",
             "冯碧落","言子夜","许小寒","许峰仪","段绫卿","郑川嫦","章云藩","乔琪乔","沈世钧",
             "顾曼桢","顾曼璐","祝鸿才","张豫瑾","许叔惠","石翠芝","邵之雍","流苏","柳原","薇龙",
             "七巧","季泽","娇蕊","振保","传庆","丹朱","碧落","子夜","小寒","峰仪","绫卿","川嫦",
             "云藩","睇睇","睨儿","曼桢","世钧","曼璐","鸿才","豫瑾","叔惠","翠芝","金根","月香",
             "刘荃","黄绢","九莉","蕊秋","楚娣","之雍","九林","比比","翠华","乃德","燕山","荀桦",
             "秀男","碧桃","绪哥哥","简炜","琵琶","榆溪","荣珠","珊瑚","赵珏","恩娟","芷琪","萱望",
             "司徒华","李外"]
    NAMES = sorted(set(NAMES), key=len, reverse=True)
    texts = []
    for r in corpus:
        t = r["text"]
        for n in NAMES:
            t = t.replace(n, "名")
        texts.append(t)
    vec = CountVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2, binary=True)
    pred = np.empty(len(y), dtype=object)
    probs = np.zeros((len(y), 3))
    for w in sorted(set(unit)):
        tr = np.where(unit != w)[0]
        te = np.where(unit == w)[0]
        vec.fit([texts[i] for i in tr])
        Xtr, Xte = vec.transform([texts[i] for i in tr]), vec.transform([texts[i] for i in te])
        sel = SelectKBest(chi2, k=min(K, Xtr.shape[1])).fit(Xtr, y[tr])
        Xtr, Xte = sel.transform(Xtr), sel.transform(Xte)
        clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced")
        clf.fit(Xtr, y[tr])
        P = clf.predict_proba(Xte)
        cols = [list(clf.classes_).index(c) for c in CLASSES]
        probs[te] = P[:, cols]
        pred[te] = clf.predict(Xte)
    with open("脚本/loo_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        wtr = csv.writer(f)
        wtr.writerow(["uid", "unit", "true", "pred", "p_early", "p_mid", "p_late"])
        for i in range(len(y)):
            wtr.writerow([i, unit[i], y[i], pred[i], round(probs[i][0], 4), round(probs[i][1], 4), round(probs[i][2], 4)])
    print("acc:", accuracy_score(y, pred), "f1:", f1_score(y, pred, average="macro"))

# ---------- 图3: 三时期平均情感分 ±95%CI ----------
rng = np.random.default_rng(7)
means, lo, hi = [], [], []
for p in CLASSES:
    v = score[y == p]
    boots = [rng.choice(v, len(v), replace=True).mean() for _ in range(2000)]
    p_lo = np.percentile(boots, 2.5)
    p_hi = np.percentile(boots, 97.5)
    means.append(v.mean())
    lo.append(v.mean() - p_lo)   # yerr 需为正的幅度
    hi.append(p_hi - v.mean())
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
bars = ax.bar([0, 1, 2], means, yerr=[lo, hi], capsize=6,
              color=[C[p] for p in CLASSES], width=0.55, edgecolor="white")
for i, m in enumerate(means):
    ax.text(i, m + hi[i] + 0.06, f"{m:.2f}", ha="center", fontsize=12, fontweight="bold")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["早期\n(传奇, n=220)", "中期\n(秧歌·赤地之恋, n=439)", "晚期\n(四部, n=1138)"], fontsize=11)
ax.set_ylabel("平均情感分 (0 中性 – 4 强正面)", fontsize=11)
ax.set_title("三个时期的平均情感分(95% 置信区间)", fontsize=14, pad=10)
ax.set_ylim(0, max(np.array(means) + np.array(hi)) * 1.22)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("圖/图R6_三时期平均情感分.png", bbox_inches="tight")
plt.close()

# ---------- 图4: 混合矩阵 ----------
cm = np.zeros((3, 3))
for i in range(len(y)):
    cm[CLASSES.index(y[i]), CLASSES.index(pred[i])] += 1
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=300)
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
labels = ["早期", "中期", "晚期"]
for i in range(3):
    for j in range(3):
        cnt, pct = int(cm[i, j]), cmn[i, j] * 100
        ax.text(j, i, f"{cnt}\n{pct:.1f}%", ha="center", va="center", fontsize=12,
                color="white" if cmn[i, j] > 0.55 else "#222",
                fontweight="bold" if i == j else "normal")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(labels, fontsize=12); ax.set_yticklabels(labels, fontsize=12)
ax.set_xlabel("模型预测", fontsize=12)
ax.set_ylabel("真实时期", fontsize=12)
ax.set_title("时期分类器混淆矩阵(单元留一验证)", fontsize=14, pad=10)
plt.colorbar(im, ax=ax, fraction=0.046, label="行内占比")
plt.tight_layout()
plt.savefig("圖/图R4_混淆矩阵.png", bbox_inches="tight")
plt.close()

# ---------- 图5: 概率散点 ----------
fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=300)
for p in CLASSES:
    m = y == p
    ax.scatter(probs[m, 0], probs[m, 2], s=9, c=C[p], alpha=0.45, label=p + "期(真实)", edgecolors="none")
ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#AAA")
ax.text(0.06, 0.92, "像早期", fontsize=12, color=C["早"], fontweight="bold")
ax.text(0.80, 0.92, "像晚期", fontsize=12, color=C["晚"], fontweight="bold")
ax.text(0.42, 0.06, "像中期\n(P早、P晚都低)", fontsize=11, color=C["中"], ha="center")
ax.set_xlabel("P(早期)", fontsize=12)
ax.set_ylabel("P(晚期)", fontsize=12)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.set_title("分类器对全部 1797 段的时期概率\n(每段概率由未见过该作品的模型给出)", fontsize=14, pad=10)
ax.legend(loc="lower right", fontsize=11, frameon=True)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("圖/图R7_分类器概率散点.png", bbox_inches="tight")
plt.close()

# ---------- 图6: 各单元命中率 ----------
unit_acc = []
for w in sorted(set(unit)):
    m = unit == w
    unit_acc.append((w, y[m][0], (pred[m] == y[m]).mean(), m.sum()))
unit_acc.sort(key=lambda t: t[2])
fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=300)
names = [t[0] for t in unit_acc]
vals = [t[2] * 100 for t in unit_acc]
cols = [C[t[1]] for t in unit_acc]
ax.barh(range(len(unit_acc)), vals, color=cols, height=0.62, edgecolor="white")
for i, (w, p, a, n) in enumerate(unit_acc):
    ax.text(a * 100 + 1, i, f"{a*100:.0f}%  (n={n})", va="center", fontsize=9.5, color="#444")
ax.set_yticks(range(len(unit_acc)))
ax.set_yticklabels(names, fontsize=10)
ax.set_xlim(0, 118)
ax.set_xticks(range(0, 101, 20))
ax.set_xlabel("命中率 %", fontsize=11)
ax.set_title("各单元(短篇/长篇)被正确判期的比例", fontsize=14, pad=10)
handles = [plt.Rectangle((0, 0), 1, 1, color=C[p]) for p in CLASSES]
ax.legend(handles, ["早期", "中期", "晚期"], loc="lower right", fontsize=10, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("圖/图R5_各单元命中率.png", bbox_inches="tight")
plt.close()

# ---------- 图7: 三线图(ternary) ----------
E = np.array([0.5, np.sqrt(3)/2])
Mv = np.array([0.0, 0.0])
Lv = np.array([1.0, 0.0])
pos = probs @ np.array([E, Mv, Lv])
fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=300)
tri = plt.Polygon([E, Mv, Lv], fill=False, edgecolor="#999999", lw=1.4)
ax.add_patch(tri)
for t in [0.2, 0.4, 0.6, 0.8]:
    for A, B, C2 in [(E, Mv, Lv), (Mv, E, Lv), (Lv, E, Mv)]:
        p1, p2 = t*A + (1-t)*B, t*A + (1-t)*C2
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#EDEAE2", lw=0.9, zorder=0)
for p in CLASSES:
    m = y == p
    ax.scatter(pos[m, 0], pos[m, 1], s=12, c=C[p], alpha=0.4, label=p+"期(真实)", edgecolors="none")
    cent = pos[m].mean(axis=0)
    ax.scatter(*cent, s=250, marker="X", c=C[p], edgecolors="white", linewidths=2, zorder=5)
    dy = 16 if p != "早" else -22
    ax.annotate(f"{p}期中心", cent, textcoords="offset points", xytext=(0, dy),
                ha="center", fontsize=11, fontweight="bold", color=C[p])
ax.text(0.5, np.sqrt(3)/2 + 0.045, "100% 早期", ha="center", fontsize=13, fontweight="bold", color=C["早"])
ax.text(-0.02, -0.055, "100% 中期", ha="center", fontsize=13, fontweight="bold", color=C["中"])
ax.text(1.02, -0.055, "100% 晚期", ha="center", fontsize=13, fontweight="bold", color=C["晚"])
ax.set_xlim(-0.1, 1.1)
ax.set_ylim(-0.1, np.sqrt(3)/2 + 0.1)
ax.axis("off")
ax.set_title("分类器对全部 1797 段的时期概率(三线图)\n离哪个角越近=模型越认为像那个时期", fontsize=13, pad=8)
ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.75), fontsize=10, frameon=True)
plt.tight_layout()
plt.savefig("圖/图R8_分类器三线图.png", bbox_inches="tight")
plt.close()

print("done: 图3 图4 图5 图6 图7")
