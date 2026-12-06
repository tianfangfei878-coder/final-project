# -*- coding: utf-8 -*-
"""导出 LOO 模型对每段的预测概率 → 生成自包含交互网页 分类器可视化.html (第一版散点图)"""
import csv, json
import numpy as np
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

texts = [mask_names(r["text"]) for r in corpus]
y = np.array([PERIOD[r["work"]] for r in corpus])
units = np.array([("传奇·" + r["sub"]) if r["work"] == "传奇" else r["work"] for r in corpus])

CLASSES = ["早", "中", "晚"]
vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
probs = np.zeros((len(y), 3))
preds = np.empty(len(y), dtype=object)
for w in sorted(set(units)):
    tr = np.where(units != w)[0]
    te = np.where(units == w)[0]
    vec.fit([texts[i] for i in tr])
    clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced")
    clf.fit(vec.transform([texts[i] for i in tr]), y[tr])
    P = clf.predict_proba(vec.transform([texts[i] for i in te]))
    cols = [list(clf.classes_).index(c) for c in CLASSES]
    probs[te] = P[:, cols]
    preds[te] = clf.predict(vec.transform([texts[i] for i in te]))

acc = accuracy_score(y, preds)
f1m = f1_score(y, preds, average="macro")
print(f"三分类 LOO: acc={acc:.3f} macroF1={f1m:.3f}")

data = []
for i, r in enumerate(corpus):
    unit = units[i]
    data.append({
        "u": i, "w": r["work"], "s": r["sub"], "g": unit,
        "p": y[i], "pr": preds[i],
        "pe": round(float(probs[i][0]), 4), "pm": round(float(probs[i][1]), 4), "pl": round(float(probs[i][2]), 4),
        "ok": 1 if preds[i] == y[i] else 0,
        "t": r["text"],
    })

unit_summary = []
for w in sorted(set(units)):
    idx = [d for d in data if d["g"] == w]
    unit_summary.append({
        "g": w, "n": len(idx),
        "ok": sum(d["ok"] for d in idx),
        "p": idx[0]["p"],
    })
print("units:", len(unit_summary))

HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>张爱玲时期分类器 · 交互可视化</title>
<style>
  :root { --c-early:#3B7DB8; --c-mid:#E0A24C; --c-late:#B23B3B; }
  * { box-sizing:border-box; }
  body { font-family:"PingFang SC","Hiragino Sans GB",sans-serif; margin:0; background:#FAFAF8; color:#222; }
  header { padding:22px 30px 10px; }
  h1 { font-size:22px; margin:0 0 4px; }
  .sub { color:#666; font-size:13px; }
  .badges { display:flex; gap:12px; margin:14px 0 4px; flex-wrap:wrap; }
  .badge { background:#fff; border:1px solid #E3E1DC; border-radius:10px; padding:10px 16px; box-shadow:0 1px 3px rgba(0,0,0,.04); }
  .badge b { font-size:22px; display:block; }
  .badge span { font-size:12px; color:#777; }
  main { padding:0 30px 40px; }
  section { background:#fff; border:1px solid #E8E6E1; border-radius:12px; padding:18px 20px; margin-top:18px; }
  h2 { font-size:16px; margin:2px 0 10px; }
  .hint { font-size:12.5px; color:#888; margin:0 0 10px; }
  #scatterWrap { display:flex; gap:0; }
  #scatter { background:
     linear-gradient(to right, rgba(59,125,184,.06), rgba(178,59,59,.06)); border:1px solid #EEE; border-radius:8px; }
  .legend { display:flex; gap:14px; font-size:13px; margin:6px 0; }
  .legend .dot { display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:5px; vertical-align:-1px; }
  .unit-row { display:flex; align-items:center; gap:10px; margin:3px 0; cursor:pointer; padding:2px 6px; border-radius:6px; }
  .unit-row:hover { background:#F5F4F0; }
  .unit-row.selected { background:#EEF3F8; }
  .unit-name { width:190px; font-size:12.5px; text-align:right; flex-shrink:0; }
  .unit-bar { flex:1; height:16px; background:#F0EEE9; border-radius:4px; position:relative; overflow:hidden; }
  .unit-fill { height:100%; border-radius:4px; }
  .unit-num { width:110px; font-size:12px; color:#555; flex-shrink:0; }
  #detail { position:sticky; bottom:0; display:none; background:#FFFDF7; border:1px solid #E5DCC3; border-radius:12px;
            padding:16px 20px; margin-top:18px; box-shadow:0 -2px 10px rgba(0,0,0,.05); max-height:45vh; overflow:auto; }
  #detail h3 { margin:0 0 6px; font-size:15px; }
  .prob-line { display:flex; align-items:center; gap:8px; margin:4px 0; font-size:12.5px; }
  .prob-line .lab { width:44px; color:#555; }
  .prob-line .bar { flex:1; height:14px; background:#F0EEE9; border-radius:4px; overflow:hidden; }
  .prob-line .bar i { display:block; height:100%; }
  .tag { display:inline-block; padding:2px 8px; border-radius:20px; font-size:12px; color:#fff; margin-right:6px; }
  #detailText { font-size:13.5px; line-height:1.9; margin-top:10px; border-top:1px dashed #E0D8C0; padding-top:10px; white-space:pre-wrap; }
  #closeDetail { float:right; cursor:pointer; border:none; background:none; font-size:16px; color:#999; }
  .filters { display:flex; gap:14px; align-items:center; margin:8px 0 12px; font-size:13px; flex-wrap:wrap; }
  select { padding:4px 8px; border-radius:6px; border:1px solid #CCC; font-size:13px; }
  label.chk { cursor:pointer; }
  #cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(330px,1fr)); gap:10px; }
  .card { border:1px solid #E6E4DF; border-radius:10px; padding:10px 12px; font-size:12.5px; cursor:pointer; background:#fff; }
  .card:hover { border-color:#B9C6D2; }
  .card .meta { display:flex; gap:6px; align-items:center; margin-bottom:6px; flex-wrap:wrap; }
  .card .txt { color:#444; line-height:1.7; max-height:88px; overflow:hidden; }
  .wrong { outline:2px solid #B23B3B33; }
  .pill { padding:1px 7px; border-radius:12px; font-size:11px; color:#fff; }
</style>
</head>
<body>
<header>
  <h1>张爱玲时期分类器 · 交互可视化</h1>
  <div class="sub">字符 n-gram + 逻辑回归 · 人名打码 · 单元留一验证(《传奇》按短篇, 其余按整本) · 每段概率由未见过该单元的模型给出</div>
  <div class="badges">
    <div class="badge"><b id="bAcc">–</b><span>三分类准确率</span></div>
    <div class="badge"><b id="bF1">–</b><span>宏 F1</span></div>
    <div class="badge"><b id="bBase">–</b><span>基线(全猜晚期)</span></div>
    <div class="badge"><b id="bWrong">–</b><span>判错段落数</span></div>
  </div>
  <div class="legend">
    <span><span class="dot" style="background:var(--c-early)"></span>早期 传奇</span>
    <span><span class="dot" style="background:var(--c-mid)"></span>中期 秧歌·赤地之恋</span>
    <span><span class="dot" style="background:var(--c-late)"></span>晚期</span>
  </div>
</header>
<main>
<section>
  <h2>① 模型眼中的每个段落</h2>
  <p class="hint">每个点 = 一段 500 字。横轴 = 模型认为是「早期」的概率，纵轴 = 「晚期」的概率；颜色 = 真实时期。左上=像早期，右边=像晚期，中间偏下=像中期。点击任意点看模型给它的三个概率与原文。<label class="chk" style="margin-left:14px"><input type="checkbox" id="showWrong"> 只描边判错的段落</label><label class="chk" style="margin-left:14px"><input type="checkbox" id="onlyWrong"> 隐藏判对的</label></p>
  <div id="scatterWrap"><svg id="scatter" width="820" height="620"></svg></div>
</section>

<section>
  <h2>② 每个单元(短篇/长篇)的命中率</h2>
  <p class="hint">按命中率排序；颜色 = 该单元真实时期。点击一行 → 高亮①中该单元的点。</p>
  <div id="unitBars"></div>
</section>

<section>
  <h2>③ 逐段核对</h2>
  <div class="filters">
    单元 <select id="fUnit"><option value="">全部</option></select>
    <label class="chk"><input type="checkbox" id="fWrong"> 只看判错</label>
    <span id="fCount" style="color:#888"></span>
  </div>
  <div id="cards"></div>
</section>

<div id="detail">
  <button id="closeDetail">✕</button>
  <h3 id="dTitle"></h3>
  <div id="dTags"></div>
  <div id="dProbs"></div>
  <div id="detailText"></div>
</div>
</main>
<script>
const DATA = __DATA__;
const UNITS = __UNITS__;
const ACC = __ACC__, F1M = __F1M__;
const C = {"早":"#3B7DB8","中":"#E0A24C","晚":"#B23B3B"};
const CLS = {"早":"早期","中":"中期","晚":"晚期"};
document.getElementById("bAcc").textContent = (ACC*100).toFixed(1)+"%";
document.getElementById("bF1").textContent = F1M.toFixed(3);
document.getElementById("bBase").textContent = (DATA.filter(d=>d.p==="晚").length/DATA.length*100).toFixed(1)+"%";
document.getElementById("bWrong").textContent = DATA.filter(d=>!d.ok).length;

/* ---------- ① scatter ---------- */
const svg = document.getElementById("scatter");
const W = 820, H = 620, M = {l:56, r:14, t:14, b:44};
const X0 = M.l, X1 = W-M.r, Y0 = H-M.b, Y1 = M.t;
function x(v){ return X0 + (X1-X0)*v; }
function y(v){ return Y0 - (Y0-Y1)*v; }
function el(n, at){ const e = document.createElementNS("http://www.w3.org/2000/svg", n);
  for(const k in at) e.setAttribute(k, at[k]); return e; }
svg.appendChild(el("line",{x1:X0,y1:Y0,x2:X1,y2:Y0,stroke:"#999"}));
svg.appendChild(el("line",{x1:X0,y1:Y0,x2:X0,y2:Y1,stroke:"#999"}));
for(let t=0;t<=1.001;t+=0.25){
  svg.appendChild(el("line",{x1:x(t),y1:Y0,x2:x(t),y2:Y0+5,stroke:"#999"}));
  svg.appendChild(el("line",{x1:X0-5,y1:y(t),x2:X0,y2:y(t),stroke:"#999"}));
  const tx = el("text",{x:x(t),y:Y0+20,"text-anchor":"middle","font-size":"11",fill:"#666"});
  tx.textContent = Math.round(t*100)+"%"; svg.appendChild(tx);
  const ty = el("text",{x:X0-8,y:y(t)+4,"text-anchor":"end","font-size":"11",fill:"#666"});
  ty.textContent = Math.round(t*100)+"%"; svg.appendChild(ty);
}
const lx = el("text",{x:(X0+X1)/2,y:H-6,"text-anchor":"middle","font-size":"12",fill:"#555","class":"axis-label"});
lx.textContent = "P(早期)"; svg.appendChild(lx);
const ly = el("text",{x:14,y:(Y0+Y1)/2,"text-anchor":"middle","font-size":"12",fill:"#555",
  transform:`rotate(-90 14 ${(Y0+Y1)/2})`});
ly.textContent = "P(晚期)"; svg.appendChild(ly);

const tip = document.createElement("div");
tip.style.cssText = "position:fixed;pointer-events:none;background:#222;color:#fff;padding:5px 9px;border-radius:6px;font-size:12px;display:none;z-index:9";
document.body.appendChild(tip);

let selectedUnit = null;
const circles = [];
DATA.forEach((d,i)=>{
  const c = el("circle",{cx:x(d.pe), cy:y(d.pl), r:3.2, fill:C[d.p], "fill-opacity":0.75});
  c.dataset.uid = i; c.dataset.unit = d.g;
  c.addEventListener("mouseenter", e=>{ tip.style.display="block";
    tip.innerHTML = `${d.g} · 段${d.u}<br>真:${CLS[d.p]} / 判:${CLS[d.pr]}${d.ok?"":" <b>✗</b>"}`;
    tip.style.left = (e.clientX+12)+"px"; tip.style.top = (e.clientY+12)+"px"; });
  c.addEventListener("mousemove", e=>{ tip.style.left=(e.clientX+12)+"px"; tip.style.top=(e.clientY+12)+"px"; });
  c.addEventListener("mouseleave", ()=> tip.style.display="none");
  c.addEventListener("click", ()=> showDetail(d));
  svg.appendChild(c); circles.push(c);
});
function applyScatterFilter(){
  const hideOK = document.getElementById("onlyWrong").checked;
  circles.forEach(c=>{
    const d = DATA[c.dataset.uid];
    let vis = true;
    if(hideOK && d.ok) vis = false;
    if(selectedUnit && d.g !== selectedUnit) vis = false;
    c.style.display = vis ? "" : "none";
    c.setAttribute("stroke", (!d.ok && document.getElementById("showWrong").checked) ? "#000" : "none");
    c.setAttribute("stroke-width", 1.2);
  });
}
document.getElementById("showWrong").onchange = applyScatterFilter;
document.getElementById("onlyWrong").onchange = applyScatterFilter;

/* ---------- ② unit bars ---------- */
const uSorted = [...UNITS].sort((a,b)=> (b.ok/b.n)-(a.ok/a.n));
const barBox = document.getElementById("unitBars");
uSorted.forEach(u=>{
  const acc = u.ok/u.n;
  const row = document.createElement("div"); row.className = "unit-row";
  const nm = document.createElement("div"); nm.className="unit-name"; nm.textContent = u.g;
  const bar = document.createElement("div"); bar.className="unit-bar";
  const fill = document.createElement("div"); fill.className="unit-fill";
  fill.style.width = (acc*100)+"%"; fill.style.background = C[u.p];
  bar.appendChild(fill);
  const num = document.createElement("div"); num.className="unit-num";
  num.textContent = `${u.ok}/${u.n} (${(acc*100).toFixed(0)}%)`;
  row.append(nm, bar, num);
  row.onclick = ()=>{
    if(selectedUnit === u.g){ selectedUnit = null; row.classList.remove("selected"); }
    else { document.querySelectorAll(".unit-row").forEach(r=>r.classList.remove("selected"));
      selectedUnit = u.g; row.classList.add("selected");
      document.getElementById("fUnit").value = u.g; renderCards(); }
    applyScatterFilter();
  };
  barBox.appendChild(row);
});

/* ---------- ③ cards ---------- */
const selU = document.getElementById("fUnit");
UNITS.forEach(u=>{ const o=document.createElement("option"); o.value=u.g; o.textContent=u.g; selU.appendChild(o); });
function renderCards(){
  const fu = selU.value, fw = document.getElementById("fWrong").checked;
  const box = document.getElementById("cards"); box.innerHTML = "";
  let shown = 0;
  DATA.forEach(d=>{
    if(fu && d.g!==fu) return;
    if(fw && d.ok) return;
    if(selectedUnit && d.g!==selectedUnit) return;
    shown++;
    const card = document.createElement("div"); card.className = "card" + (d.ok?"":" wrong");
    card.innerHTML = `<div class="meta">
        <span class="pill" style="background:${C[d.p]}">${CLS[d.p]}</span>
        <span class="pill" style="background:${d.ok?"#888":"#B23B3B"}">${d.ok?"判对":"判成"+CLS[d.pr]}</span>
        <span style="color:#999">段${d.u} · P(早)${(d.pe*100).toFixed(0)}% P(中)${(d.pm*100).toFixed(0)}% P(晚)${(d.pl*100).toFixed(0)}%</span>
      </div>
      <div class="txt">${d.t.slice(0,160)}…</div>`;
    card.onclick = ()=> showDetail(d);
    box.appendChild(card);
  });
  document.getElementById("fCount").textContent = `显示 ${shown} / ${DATA.length} 段`;
}
selU.onchange = renderCards;
document.getElementById("fWrong").onchange = renderCards;
renderCards();

/* ---------- detail ---------- */
function showDetail(d){
  const dt = document.getElementById("detail");
  dt.style.display = "block";
  document.getElementById("dTitle").textContent = `${d.g} · 第 ${d.u+1} 段 (uid ${d.u})`;
  document.getElementById("dTags").innerHTML =
    `<span class="tag" style="background:${C[d.p]}">真实:${CLS[d.p]}</span>
     <span class="tag" style="background:${d.ok?"#888":"#B23B3B"}">预测:${CLS[d.pr]}${d.ok?"":" ✗"}</span>`;
  const rows = [["早",d.pe,"#3B7DB8"],["中",d.pm,"#E0A24C"],["晚",d.pl,"#B23B3B"]]
    .sort((a,b)=>b[1]-a[1])
    .map(([k,v,col])=>`<div class="prob-line"><span class="lab">${CLS[k]}</span>
      <span class="bar"><i style="width:${v*100}%;background:${col}"></i></span>
      <span style="width:52px">${(v*100).toFixed(1)}%</span></div>`).join("");
  document.getElementById("dProbs").innerHTML = rows;
  document.getElementById("detailText").textContent = d.t;
  dt.scrollIntoView({behavior:"smooth", block:"end"});
}
document.getElementById("closeDetail").onclick = ()=> document.getElementById("detail").style.display="none";
</script>
</body>
</html>"""

out = (HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False))
           .replace("__UNITS__", json.dumps(unit_summary, ensure_ascii=False))
           .replace("__ACC__", repr(round(acc, 4)))
           .replace("__F1M__", repr(round(f1m, 4))))
with open("分类器可视化.html", "w", encoding="utf-8") as f:
    f.write(out)
import os
print("written:", os.path.getsize("分类器可视化.html")//1024, "KB")
