# -*- coding: utf-8 -*-
"""把时期分类器打包成浏览器可运行的交互网页(输入文本→预测时期)"""
import csv, json, random
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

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

texts = [mask_names(r["text"]) for r in corpus]
y = np.array([PERIOD[r["work"]] for r in corpus])
units = np.array([("传奇·" + r["sub"]) if r["work"] == "传奇" else r["work"] for r in corpus])
CLASSES = ["早", "中", "晚"]

# ---- 精简特征: 二元出现 + 卡方选 K 个 ----
K = 30000
def make_vec():
    return CountVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2, binary=True)

# 留一验证(用于在页面上如实标注该精简模型的准确率)
preds = np.empty(len(y), dtype=object)
for w in sorted(set(units)):
    tr = np.where(units != w)[0]
    te = np.where(units == w)[0]
    vec = make_vec()
    vec.fit([texts[i] for i in tr])
    Xtr = vec.transform([texts[i] for i in tr])
    Xte = vec.transform([texts[i] for i in te])
    sel = SelectKBest(chi2, k=min(K, Xtr.shape[1])).fit(Xtr, y[tr])
    clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced")
    clf.fit(sel.transform(Xtr), y[tr])
    preds[te] = clf.predict(sel.transform(Xte))
acc = accuracy_score(y, preds)
f1m = f1_score(y, preds, average="macro")
print(f"精简模型(K={K}) LOO: acc={acc:.3f} macroF1={f1m:.3f}")

# ---- 全量训练最终模型 ----
vec = make_vec()
X = vec.fit_transform(texts)
sel = SelectKBest(chi2, k=min(K, X.shape[1])).fit(X, y)
clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced")
clf.fit(sel.transform(X), y)
print("final features:", sel.transform(X).shape[1])

grams = np.array(vec.get_feature_names_out())[sel.get_support()]
order = [list(clf.classes_).index(c) for c in CLASSES]   # sklearn 按 unicode 排序为 中/早/晚, 需手动对齐
W = np.round(clf.coef_[order], 4)    # 3 × K, 行序 = CLASSES
b = np.round(clf.intercept_[order], 4)

# ---- 示例段落 ----
random.seed(77)
samples = []
per = {"早": 5, "中": 4, "晚": 5}
idxs = list(range(len(corpus)))
random.shuffle(idxs)
for i in idxs:
    if per[y[i]] <= 0:
        continue
    samples.append({"p": y[i], "g": units[i], "t": corpus[i]["text"]})
    per[y[i]] -= 1
    if all(v == 0 for v in per.values()):
        break
random.shuffle(samples)

model = {
    "classes": CLASSES,
    "acc": round(float(acc), 4), "f1": round(float(f1m), 4),
    "grams": grams.tolist(),
    "W": W.tolist(), "b": b.tolist(),
    "names": NAMES,
    "samples": samples,
}
js = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
print("model json:", len(js) // 1024, "KB")

HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>张爱玲时期鉴定器</title>
<style>
  :root { --c-early:#3B7DB8; --c-mid:#E0A24C; --c-late:#B23B3B; }
  * { box-sizing:border-box; }
  body { font-family:"PingFang SC","Hiragino Sans GB",sans-serif; margin:0; background:#F7F6F3; color:#222; }
  header { padding:26px 32px 6px; }
  h1 { font-size:24px; margin:0 0 6px; }
  .sub { color:#777; font-size:13px; line-height:1.6; }
  main { max-width:960px; margin:0 auto; padding:10px 32px 60px; }
  textarea { width:100%; height:180px; border:1px solid #D9D5CE; border-radius:12px; padding:14px;
             font-size:14.5px; line-height:1.8; resize:vertical; background:#fff; }
  textarea:focus { outline:2px solid #B9C6D2; }
  .btns { margin:12px 0; display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  button { border:none; border-radius:10px; padding:10px 22px; font-size:15px; cursor:pointer; }
  #go { background:#222; color:#fff; font-weight:600; }
  #go:hover { background:#000; }
  .ghost { background:#fff; border:1px solid #D9D5CE; font-size:13px; padding:8px 14px; color:#555; }
  .ex-chip { background:#fff; border:1px dashed #C9C4BA; border-radius:20px; padding:6px 12px; font-size:12.5px; color:#555; cursor:pointer; }
  .ex-chip:hover { border-color:#8FA3B8; color:#222; }
  #result { display:none; background:#fff; border:1px solid #E4E1DA; border-radius:14px; padding:20px 24px; margin-top:8px; }
  #verdict { font-size:30px; font-weight:700; margin:2px 0 4px; }
  .conf { color:#888; font-size:13px; margin-bottom:14px; }
  .pbar { display:flex; align-items:center; gap:10px; margin:8px 0; }
  .pbar .lab { width:64px; font-size:13px; color:#555; }
  .pbar .track { flex:1; height:20px; background:#F0EEE8; border-radius:6px; overflow:hidden; }
  .pbar .fill { height:100%; border-radius:6px; transition:width .6s ease; }
  .pbar .pct { width:56px; font-size:13px; }
  .evi { margin-top:16px; border-top:1px dashed #E0DCCF; padding-top:12px; }
  .evi h3 { font-size:13.5px; margin:0 0 8px; color:#666; font-weight:600; }
  .chip { display:inline-block; margin:3px 4px 3px 0; padding:4px 10px; border-radius:18px; font-size:13px;
          background:#F4F2EC; border:1px solid #E2DED4; }
  .chip b { font-weight:700; }
  .chip.pos { background:#EAF1E9; border-color:#BCD1BB; }
  .chip.neg { background:#F7E9E8; border-color:#D9B8B6; }
  .note { font-size:12px; color:#999; margin-top:16px; line-height:1.7; }
</style>
</head>
<body>
<header>
  <h1>张爱玲时期鉴定器</h1>
  <div class="sub">把一段张爱玲的文字粘进来 → 模型判断它更接近<b>早期(传奇) / 中期(秧歌·赤地之恋) / 晚期</b>哪个阶段。</div>
</header>
<main>
  <textarea id="input" placeholder="在此粘贴 200–1000 字左右的文字……"></textarea>
  <div class="btns">
    <button id="go">开始鉴定</button>
    <button class="ghost" id="clear">清空</button>
    <span style="color:#999;font-size:12px">试试这些例子(来自她各期作品):</span>
    <span id="examples"></span>
  </div>
  <div id="result">
    <div id="verdict"></div>
    <div class="conf" id="conf"></div>
    <div id="pbars"></div>
    <div class="evi"><h3>模型看到的证据(出现在你这段文字里的高权重特征):</h3><div id="eviBox"></div></div>
    <div class="note" id="note"></div>
  </div>
</main>
<script>
const MODEL = __MODEL__;
const C = {"早":"#3B7DB8","中":"#E0A24C","晚":"#B23B3B"};
const CLS = {"早":"早期 · 传奇时期","中":"中期 · 政治小说时期","晚":"晚期 · 回望时期"};
const grams = MODEL.grams, W = MODEL.W, b = MODEL.b;
const gramIdx = new Map(grams.map((g,i)=>[g,i]));

function maskNames(t){
  const ns = MODEL.names;
  ns.sort((a,b)=>b.length-a.length);
  for(const n of ns) t = t.split(n).join("名");
  return t;
}
function softmax3(v){
  const m = Math.max(v[0],v[1],v[2]);
  const e = v.map(x=>Math.exp(x-m));
  const s = e[0]+e[1]+e[2];
  return e.map(x=>x/s);
}
function analyze(){
  const raw = document.getElementById("input").value.trim();
  const res = document.getElementById("result");
  if(raw.length < 30){ alert("太短了——至少给 30 个字, 理想是 200–1000 字。"); return; }
  const t = maskNames(raw);
  const hit = [];              // [idx, gram]
  const seen = new Set();
  for(let i=0;i<t.length;i++){
    const g1 = t[i];
    if(!seen.has(g1) && gramIdx.has(g1)){ seen.add(g1); hit.push([gramIdx.get(g1), g1]); }
    if(i+1 < t.length){
      const g2 = t.slice(i,i+2);
      if(!seen.has(g2) && gramIdx.has(g2)){ seen.add(g2); hit.push([gramIdx.get(g2), g2]); }
    }
  }
  const scores = b.map((bi,c)=> bi + hit.reduce((s,[idx])=>s+W[c][idx], 0));
  const probs = softmax3(scores);
  const order = [0,1,2].sort((a,b)=>probs[b]-probs[a]);
  const top = order[0];

  res.style.display = "block";
  const v = document.getElementById("verdict");
  v.textContent = CLS[MODEL.classes[top]];
  v.style.color = C[MODEL.classes[top]];
  const conf = document.getElementById("conf");
  conf.textContent = (probs[top]*100 >= 70 ? "把握较大" : probs[top]*100 >= 45 ? "有一定把握" : "不太确定")
    + ` — ${t.length} 字 · 模型置信 ${(probs[top]*100).toFixed(1)}%`;
  document.getElementById("pbars").innerHTML = MODEL.classes.map((c,i)=>
    `<div class="pbar"><span class="lab">${CLS[c].split(" ·")[0]}</span>
      <span class="track"><span class="fill" style="width:${probs[i]*100}%;background:${C[c]}"></span></span>
      <span class="pct">${(probs[i]*100).toFixed(1)}%</span></div>`).join("");

  // 证据: 对预测类贡献最大的出现在文中的 n-gram
  const ev = hit.map(([idx,g])=>({g, w: W[top][idx]})).sort((a,b)=>b.w-a.w);
  const pos = ev.filter(e=>e.w>0).slice(0,10);
  const neg = ev.filter(e=>e.w<0).slice(-5).reverse();
  document.getElementById("eviBox").innerHTML =
    pos.map(e=>`<span class="chip pos">「${e.g}」 <b>+${e.w.toFixed(2)}</b></span>`).join("")
    + (neg.length ? "<br><span style='color:#999;font-size:12px'>反向证据(把这些特征往别的时期拉):</span><br>"
      + neg.map(e=>`<span class="chip neg">「${e.g}」 <b>${e.w.toFixed(2)}</b></span>`).join("") : "");
  document.getElementById("note").innerHTML =
    `说明: 特征为人名打码后的字符 1–2 gram, 逻辑回归; 留一验证准确率 <b>${(MODEL.acc*100).toFixed(1)}%</b> (基线 ${(100-DATA_IS_NEEDED)}%)。人名会被自动替换, 防止靠角色名作弊; 粘贴时最好去掉章节号/标点噪音。预测的是"文体风格", 不代表创作年份。`;
  res.scrollIntoView({behavior:"smooth"});
}
document.getElementById("go").onclick = analyze;
document.getElementById("input").addEventListener("keydown", e=>{
  if((e.metaKey||e.ctrlKey) && e.key === "Enter") analyze();
});
document.getElementById("clear").onclick = ()=>{
  document.getElementById("input").value = "";
  document.getElementById("result").style.display = "none";
};
const exBox = document.getElementById("examples");
MODEL.samples.forEach(s=>{
  const b = document.createElement("button");
  b.className = "ex-chip";
  b.textContent = s.g + " · " + CLS[s.p].split(" ·")[0];
  b.onclick = ()=>{
    document.getElementById("input").value = s.t;
    analyze();
  };
  exBox.appendChild(b);
});
</script>
</body>
</html>"""

html = HTML.replace("__MODEL__", js)
# 基线写死(晚期占比 63.3%)
html = html.replace("100-DATA_IS_NEEDED", "63.3")
with open("时期鉴定器.html", "w", encoding="utf-8") as f:
    f.write(html)
import os
print("written 时期鉴定器.html:", os.path.getsize("时期鉴定器.html")//1024, "KB")
