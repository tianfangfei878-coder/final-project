#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_review.html — 仅11段: 威胁规则裁决复核 (A组员确认用)"""
import csv, json

meta = {int(r['uid']): r for r in csv.DictReader(open('annotated500.csv'))}
data = [
    # (uid, 人工判分, 规则判定, 维持原因)
    (1493, 2, 1, "母亲砸门窥浴——敌意发怒，但无威胁恐吓语言"),
    (940,  2, 1, "琵琶想揍『老鬼』——儿童的愤怒幻想，无人身威胁"),
    (548,  2, 1, "干部的愤懑——内心气愤，非冲突中的威胁"),
    (958,  2, 1, "初一睡过头大哭——委屈，不涉及冲突威胁"),
    (939,  2, 1, "佟干被夫打哭——暴力在叙述中被转述，对话本身无威胁"),
    (538,  2, 1, "沙明下落不明——荒凉忧虑，非威胁"),
    (1001, 2, 1, "瞎老妈子偷烟——卑微快意，无冲突"),
    (1726, 2, 1, "曲曲顶撞父亲——尖利但无恐吓内容"),
    (1763, 2, 1, "郑夫人『绝望的妇人』——冷嘲独白，无威胁"),
    (574,  2, 2, "维持2：谭大娘嚷『让他们去报告去！去立功去！』——举报威胁，够格"),
    (870,  2, 2, "维持2：『让你枪毙去，谁再救你不是人』——死亡威胁，够格"),
]
cards = []
SCORE_LABEL = {0:'0 中性',1:'1 弱负面',2:'2 强负面',3:'3 弱正面',4:'4 强正面'}
CLS = {0:'s0',1:'s1',2:'s2',3:'s3',4:'s4'}
for uid, h, f, why in data:
    r = meta[uid]
    cards.append(f'''<div class="card" data-uid="{uid}" data-keep="{1 if f==h else 0}">
  <div class="head">
    <span class="work">{r["work"]}</span><span class="sub">{r["sub"]} · 第{r["passage_id"]}段</span>
    <span class="uid">uid {uid}</span>
    <span class="pill human">{SCORE_LABEL[h]}</span><span class="arrow">→</span>
    <span class="pill final {CLS[f]}">{SCORE_LABEL[f]}</span>
  </div>
  <div class="why">{why}</div>
  <div class="text">{r["reason"]}</div>
  <div class="check">
    <label><input type="radio" name="c{uid}" value="rule" checked> 同意规则判定（{SCORE_LABEL[f]}）</label>
    <label><input type="radio" name="c{uid}" value="human"> 维持人工判定（{SCORE_LABEL[h]}）</label>
  </div>
</div>''')

payload = json.dumps([dict(uid=u, human=h, final=f, work=meta[u]['work'], pid=meta[u]['passage_id'])
                      for u, h, f, _ in data], ensure_ascii=False)
SCORE_JS = json.dumps(SCORE_LABEL, ensure_ascii=False)

html = f'''<!DOCTYPE html>
<html lang="zh-Hans"><head><meta charset="utf-8">
<title>威胁规则裁决复核 · 11段</title>
<style>
 body {{ margin:0; background:#f4f2ee; color:#2c2a26; font-family:"Songti SC","Noto Serif CJK SC",serif; }}
 .bar {{ position:sticky; top:0; z-index:5; background:#fffef9; border-bottom:1px solid #ddd6c8;
        padding:10px 16px; display:flex; align-items:center; gap:16px;
        font-family:-apple-system,"PingFang SC",sans-serif; font-size:14px; }}
 .bar span {{ color:#7a6f5d; }}
 .bar button {{ cursor:pointer; background:#2c2a26; color:#fff; border:0; border-radius:6px; padding:7px 14px;
               font:inherit; margin-left:auto; }}
 main {{ max-width:860px; margin:0 auto; padding:18px 16px 100px; }}
 .hint {{ background:#fdf8e7; border:1px solid #e8d98a; border-radius:8px; padding:10px 14px; margin-bottom:18px;
         font-family:-apple-system,"PingFang SC",sans-serif; font-size:13.5px; line-height:1.7; }}
 .card {{ background:#fffef9; border:1px solid #e3dccb; border-radius:10px; padding:14px 18px; margin-bottom:16px; }}
 .head {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; font-family:-apple-system,"PingFang SC",sans-serif; font-size:13px; }}
 .work {{ font-weight:700; font-size:14px; }}
 .uid {{ color:#b3a992; margin-left:auto; }}
 .pill {{ border-radius:5px; padding:2px 10px; color:#fff; font-weight:700; font-size:12.5px; }}
 .human {{ background:#8a8f98; }}
 .arrow {{ color:#a89d88; }}
 .s1 {{ background:#2f6fed; }} .s2 {{ background:#d63947; }}
 .why {{ font-family:-apple-system,"PingFang SC",sans-serif; font-size:13px; color:#1a6b3a; background:#e9f6ee;
         border-radius:6px; padding:6px 10px; margin:8px 0; }}
 .text {{ font-size:14.5px; line-height:1.9; color:#5a5248; }}
 .check {{ display:flex; gap:18px; margin-top:10px; padding-top:8px; border-top:1px dashed #e0d8c6;
          font-family:-apple-system,"PingFang SC",sans-serif; font-size:14px; }}
</style></head>
<body>
<div class="bar"><b>威胁规则裁决复核（仅11段）</b><span id="st"></span><button id="ex">导出复核结果 (CSV)</button></div>
<main>
<div class="hint">
  你们定的规则：<b>语言冲突要达到「恐吓威胁」的程度（如"你全家都得死"）才算 2 强负面，否则算 1 弱负面。</b><br>
  下面每段显示：人工原判 → 按规则判定。灰色=人工原判，彩色=规则判定。每段选一个结论即可，选完点右上角导出，发回来。
</div>
{chr(10).join(cards)}
</main>
<script>
const DATA = {payload};
const LABEL = {SCORE_JS};
const $ = s => document.querySelector(s);
const store = JSON.parse(localStorage.getItem('ruleReview') || '{{}}');
function renderStat() {{
  const n = Object.keys(store).length;
  $('#st').textContent = `已确认 ${{n}} / ${{DATA.length}}`;
}}
document.querySelectorAll('.card').forEach(c => {{
  const uid = c.dataset.uid;
  c.querySelectorAll('input[type=radio]').forEach(r => r.addEventListener('change', () => {{
    store[uid] = r.value; localStorage.setItem('ruleReview', JSON.stringify(store)); renderStat();
  }}));
}});
$('#ex').onclick = () => {{
  const lines = ['uid,work,passage_id,human_score,final_score,decision'];
  for (const d of DATA) {{
    lines.push([d.uid, d.work, d.pid, d.human, d.final, store[d.uid] || ''].join(','));
  }}
  const blob = new Blob(['\\ufeff' + lines.join('\\n')], {{type:'text/csv'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'rule_review_results.csv'; a.click();
}};
renderStat();
</script></body></html>'''
open('verify_review.html','w').write(html)
print('saved verify_review.html,', len(data), 'cards')
