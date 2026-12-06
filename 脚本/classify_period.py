# -*- coding: utf-8 -*-
"""RQ2: 时期分类器(人名打码, 情感分特征对比)
CV单元: 《传奇》按短篇, 其余按整本书"""
import csv
import numpy as np
from collections import Counter
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

rows = list(csv.DictReader(open("annotated_all.csv", newline="", encoding="utf-8-sig")))
corpus = list(csv.DictReader(open("passages.csv", newline="", encoding="utf-8-sig")))

PERIOD = {"传奇": "早", "秧歌": "中", "赤地之恋": "中",
          "半生缘": "晚", "小团圆": "晚", "雷峰塔": "晚", "同学少年都不贱": "晚"}

NAMES = ["白流苏","范柳原","葛薇龙","曹七巧","姜季泽","王娇蕊","佟振保","聂传庆","言丹朱",
         "冯碧落","言子夜","许小寒","许峰仪","段绫卿","郑川嫦","章云藩","乔琪乔","沈世钧",
         "顾曼桢","顾曼璐","祝鸿才","张豫瑾","许叔惠","石翠芝","邵之雍","流苏","柳原","薇龙",
         "七巧","季泽","娇蕊","振保","传庆","丹朱","碧落","子夜","小寒","峰仪","绫卿","川嫦",
         "云藩","睇睇","睨儿","曼桢","世钧","曼璐","鸿才","豫瑾","叔惠","翠芝","金根","月香",
         "刘荃","黄绢","九莉","蕊秋","楚娣","之雍","九林","比比","翠华","乃德","燕山","荀桦",
         "秀男","碧桃","绪哥哥","简炜","琵琶","榆溪","荣珠","珊瑚","赵珏","恩娟","芷琪","萱望",
         "司徒华","李外"]
NAMES.sort(key=len, reverse=True)

def mask_names(t):
    for n in NAMES:
        t = t.replace(n, "名")
    return t

texts_m = [mask_names(r["text"]) for r in corpus]
y3 = np.array([PERIOD[r["work"]] for r in corpus])
score = np.array([float(r["score"]) for r in rows]).reshape(-1, 1)

units = np.array([("传奇·" + r["sub"]) if r["work"] == "传奇" else r["work"] for r in corpus])
works_unique = sorted(set(units))

print("基线(全猜多数类'晚'): %.3f" % ((y3 == "晚").mean()))

def loo_3class(add_sentiment, label):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    preds = np.empty(len(y3), dtype=object)
    for w in works_unique:
        tr = np.where(units != w)[0]
        te = np.where(units == w)[0]
        vec.fit([texts_m[i] for i in tr])
        Xtr = vec.transform([texts_m[i] for i in tr])
        Xte = vec.transform([texts_m[i] for i in te])
        if add_sentiment:
            Xtr = hstack([Xtr, csr_matrix(score[tr])])
            Xte = hstack([Xte, csr_matrix(score[te])])
        clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced")
        clf.fit(Xtr, y3[tr])
        preds[te] = clf.predict(Xte)
    acc = accuracy_score(y3, preds)
    f1 = f1_score(y3, preds, average="macro")
    print(f"{label:<30} 准确率={acc:.3f}  宏F1={f1:.3f}")
    return preds

print("\n== 三分类 早/中/晚 (《传奇》按短篇留一, 其余按整本留一) ==")
pred_a = loo_3class(False, "A 文本特征(人名打码)")
pred_b = loo_3class(True,  "B 文本+情感分")

print("\n各留出单元被预测成什么(方案A):")
for w in works_unique:
    idx = np.where(units == w)[0]
    c = Counter(pred_a[idx])
    correct = sum(1 for i in idx if pred_a[i] == y3[i])
    print(f"   {w:<16} n={len(idx):<3} 对{correct}/{len(idx)}  " + "  ".join(f"→{k}:{v}" for k, v in c.most_common()))

print("\n== 二分类 早 vs 晚 (去掉中期) ==")
mask_el = np.where((y3 == "早") | (y3 == "晚"))[0]
y2 = y3[mask_el]
units2 = units[mask_el]
texts2 = [texts_m[i] for i in mask_el]
vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
preds2 = np.empty(len(y2), dtype=object)
for w in sorted(set(units2)):
    tr = np.where(units2 != w)[0]
    te = np.where(units2 == w)[0]
    if len(set(y2[tr])) < 2:
        continue
    vec.fit([texts2[i] for i in tr])
    clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced")
    clf.fit(vec.transform([texts2[i] for i in tr]), y2[tr])
    preds2[te] = clf.predict(vec.transform([texts2[i] for i in te]))
done = np.array([p is not None for p in preds2])
print(f"{'早vs晚(单元留一,人名打码)':<24} 准确率={accuracy_score(y2[done], preds2[done]):.3f}  宏F1={f1_score(y2[done], preds2[done], average='macro'):.3f}")
for w in sorted(set(units2)):
    idx = np.where(units2 == w)[0]
    c = Counter(preds2[idx])
    correct = sum(1 for i in idx if preds2[i] == y2[i])
    print(f"   {w:<16} n={len(idx):<3} 对{correct}/{len(idx)}  " + "  ".join(f"→{k}:{v}" for k, v in c.most_common()))
