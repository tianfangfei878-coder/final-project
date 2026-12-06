#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate verify200.html — 人工核验用自包含网页 (随机200段, seed=77)"""
import csv, random, json

rows = list(csv.DictReader(open('annotated500.csv')))
random.seed(77)
sample = random.sample(rows, 200)

with open('verify200.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['uid', 'work', 'sub', 'passage_id', 'n_chars', 'score'])
    for r in sample:
        w.writerow([r['uid'], r['work'], r['sub'], r['passage_id'], r['n_chars'], r['score']])

data = [dict(uid=int(r['uid']), work=r['work'], sub=r['sub'], pid=r['passage_id'],
             n=int(r['n_chars']), score=int(r['score']), reason=r['reason'], text=r['text'])
        for r in sample]

payload = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')

SCORE_LABEL = {0: '0 中性', 1: '1 弱负面', 2: '2 强负面', 3: '3 弱正面', 4: '4 强正面'}
SCORE_CLASS = {0: 's0', 1: 's1', 2: 's2', 3: 's3', 4: 's4'}

cards = []
for i, d in enumerate(data, 1):
    cards.append(f'''<div class="card" id="card-{d["uid"]}" data-work="{d["work"]}" data-score="{d["score"]}" data-done="0">
  <div class="head">
    <span class="idx">#{i}</span>
    <span class="work">{d["work"]}</span><span class="sub">{d["sub"]} · 第{d["pid"]}段 · {d["n"]}字</span>
    <span class="uid">uid {d["uid"]}</span>
    <span class="badge {SCORE_CLASS[d["score"]]}">{SCORE_LABEL[d["score"]]}</span>
  </div>
  <div class="reason">标注理由：{d["reason"]}</div>
  <div class="text">{d["text"]}</div>
  <div class="check" data-uid="{d["uid"]}">
    <span class="lbl">人工核验：</span>
    <label><input type="radio" name="chk{d["uid"]}" value="agree"> 评分正确</label>
    <label><input type="radio" name="chk{d["uid"]}" value="wrong"> 评分不对（应在：
      <select class="fixsel" disabled><option value="">—</option>{"".join(f'<option value="{k}">{SCORE_LABEL[k]}</option>' for k in range(5))}</select>）</label>
    <label><input type="radio" name="chk{d["uid"]}" value="skip"> 不确定/略过</label>
    <input type="text" class="note" placeholder="备注（可选）">
  </div>
</div>''')

html = '''<!DOCTYPE html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>情感标注人工核验 · 200段</title>
<style>
  :root { --s0:#8a8f98; --s1:#2f6fed; --s2:#d63947; --s3:#1a9a55; --s4:#8e44ad; }
  * { box-sizing: border-box; }
  body { margin:0; background:#f4f2ee; color:#2c2a26;
         font-family:"Songti SC","Noto Serif CJK SC","Source Han Serif SC",serif; }
  .bar { position:sticky; top:0; z-index:10; background:#fffef9; border-bottom:1px solid #ddd6c8;
         padding:10px 16px; display:flex; gap:14px; align-items:center; flex-wrap:wrap;
         font-family:-apple-system,"PingFang SC",sans-serif; font-size:14px; }
  .bar b { font-size:15px; margin-right:6px; }
  .bar select, .bar label, .bar button { font:inherit; }
  .bar select { padding:3px 6px; }
  .bar .stat { margin-left:auto; color:#7a6f5d; }
  .bar button { cursor:pointer; background:#2c2a26; color:#fff; border:0; border-radius:6px; padding:7px 14px; }
  .bar button:hover { background:#4a463f; }
  main { max-width:860px; margin:0 auto; padding:18px 16px 120px; }
  .hint { background:#fdf8e7; border:1px solid #e8d98a; border-radius:8px; padding:10px 14px;
          margin-bottom:18px; font-family:-apple-system,"PingFang SC",sans-serif; font-size:13.5px; line-height:1.7; }
  .card { background:#fffef9; border:1px solid #e3dccb; border-radius:10px; padding:14px 18px;
          margin-bottom:18px; box-shadow:0 1px 3px rgba(60,50,30,.06); }
  .card.done { outline:2px solid #b7e0c3; }
  .head { display:flex; align-items:center; gap:10px; flex-wrap:wrap;
          font-family:-apple-system,"PingFang SC",sans-serif; font-size:13px; color:#6f675a; }
  .idx { font-weight:700; color:#a89d88; }
  .work { font-weight:700; color:#2c2a26; font-size:14px; }
  .uid { color:#b3a992; margin-left:auto; }
  .badge { font-weight:700; border-radius:5px; padding:2px 10px; color:#fff; font-size:13px; }
  .s0 { background:var(--s0); } .s1 { background:var(--s1); } .s2 { background:var(--s2); }
  .s3 { background:var(--s3); } .s4 { background:var(--s4); }
  .reason { font-size:13px; color:#8a5a2b; background:#faf3e6; border-radius:6px;
            padding:6px 10px; margin:8px 0; }
  .text { font-size:16.5px; line-height:1.95; text-align:justify; }
  .check { display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-top:12px; padding-top:10px;
           border-top:1px dashed #e0d8c6; font-family:-apple-system,"PingFang SC",sans-serif; font-size:14px; }
  .check .lbl { font-weight:600; }
  .check input[type="text"] { flex:1; min-width:180px; padding:5px 8px; border:1px solid #ddd6c8; border-radius:5px; }
  .check select { padding:3px 5px; }
  @media print { .bar, .check { display:none; } .card { page-break-inside:avoid; } }
</style>
</head>
<body>
<div class="bar">
  <b>人工核验 200 段</b>
  <label>筛选作品 <select id="fWork"><option value="">全部</option>__WORKS__</select></label>
  <label>筛选分数 <select id="fScore"><option value="">全部</option>__SCORES__</select></label>
  <label><input type="checkbox" id="fTodo"> 只看未核验</label>
  <span class="stat" id="stat"></span>
  <button id="export">导出核验结果 (CSV)</button>
</div>
<main>
<div class="hint">
  评分标准：<b>0</b> 中性（纯客观叙事/景物/日常）｜<b>1</b> 弱负面（淡淡哀愁、无奈、苍凉、讽刺）｜<b>2</b> 强负面（极度悲愤、绝望、激烈冲突、恐怖、死亡）｜<b>3</b> 弱正面（平静喜悦、微弱温暖、释然、温情）｜<b>4</b> 强正面（狂喜、极度幸福、充满希望的抒情）。<br>
  随机种子77，从500段中抽200段。你选了「评分不对」后，右侧下拉会亮起，选正确分数即可；标记自动保存在本浏览器，关掉再打开也在；全部看完点右上角「导出核验结果」，把CSV发回给我即可。
</div>
__CARDS__
</main>
<script>
const DATA = __DATA__;
const $ = s => document.querySelector(s);
const store = JSON.parse(localStorage.getItem('verifyMarks') || '{}');
let total = DATA.length;

function renderStat() {
  const done = Object.keys(store).length;
  $('#stat').textContent = `已核验 ${done} / ${total}`;
}
function markCard(uid, val, fix, note) {
  store[uid] = { v: val, fix: fix || '', note: note || '' };
  localStorage.setItem('verifyMarks', JSON.stringify(store));
  const c = $('#card-' + uid);
  c.classList.toggle('done', val === 'agree' || val === 'wrong');
  c.dataset.done = val === 'skip' ? '0' : '1';
  renderStat();
}
function restore() {
  for (const uid in store) {
    const box = document.querySelector('.check[data-uid="' + uid + '"]');
    if (!box) continue;
    const m = store[uid];
    box.querySelectorAll('input[type=radio]').forEach(r => { r.checked = r.value === m.v; });
    const sel = box.querySelector('.fixsel');
    sel.disabled = m.v !== 'wrong';
    sel.value = m.fix || '';
    box.querySelector('.note').value = m.note || '';
    const c = $('#card-' + uid);
    c.classList.toggle('done', m.v === 'agree' || m.v === 'wrong');
    c.dataset.done = m.v === 'skip' ? '0' : '1';
  }
  renderStat();
}
function applyFilter() {
  const w = $('#fWork').value, sc = $('#fScore').value, todo = $('#fTodo').checked;
  document.querySelectorAll('.card').forEach(c => {
    let ok = (!w || c.dataset.work === w) && (!sc || c.dataset.score === sc);
    if (todo && c.dataset.done === '1') ok = false;
    c.style.display = ok ? '' : 'none';
  });
}
$('#fWork').onchange = applyFilter;
$('#fScore').onchange = applyFilter;
$('#fTodo').onchange = applyFilter;

document.querySelectorAll('.check').forEach(box => {
  const uid = box.dataset.uid;
  box.querySelectorAll('input[type=radio]').forEach(r => r.addEventListener('change', () => {
    markCard(uid, r.value, box.querySelector('.fixsel').value, box.querySelector('.note').value);
    box.querySelector('.fixsel').disabled = r.value !== 'wrong';
  }));
  box.querySelector('.fixsel').addEventListener('change', e => {
    const v = Object.values(store).length && store[uid] ? store[uid].v : 'wrong';
    markCard(uid, v || 'wrong', e.target.value, box.querySelector('.note').value);
  });
  box.querySelector('.note').addEventListener('input', e => {
    const m = store[uid] || { v: '', fix: '', note: '' };
    markCard(uid, m.v, m.fix, e.target.value);
  });
});
$('#export').onclick = () => {
  const head = 'uid,work,passage_id,model_score,human_verdict,human_score,note';
  const lines = [head];
  for (const d of DATA) {
    const m = store[d.uid] || { v: '', fix: '', note: '' };
    lines.push([d.uid, d.work, d.pid, d.score, m.v, m.fix, '"' + (m.note || '').replace(/"/g, '""') + '"'].join(','));
  }
  const blob = new Blob(['\\ufeff' + lines.join('\\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'verify200_results.csv';
  a.click();
};
restore();
</script>
</body>
</html>'''

works = sorted({d['work'] for d in data})
scores = sorted({d['score'] for d in data})
html = html.replace('__WORKS__', ''.join(f'<option>{w}</option>' for w in works))
html = html.replace('__SCORES__', ''.join(f'<option value="{s}">{SCORE_LABEL[s]}</option>' for s in scores))
html = html.replace('__CARDS__', '\n'.join(cards))
html = html.replace('__DATA__', payload)

open('verify200.html', 'w').write(html)
print('saved verify200.html,', len(data), 'cards, works:', works)
