<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>音画同步审阅 - ${chunk_title}</title>
<style>
  body { font-family: "Noto Sans SC", "Microsoft YaHei", sans-serif; background: #0f1117; color: #e6edf3; margin: 0; padding: 24px; }
  h1 { margin: 0 0 6px; font-size: 20px; }
  .meta { color: #8b949e; font-size: 13px; margin-bottom: 18px; line-height: 1.5; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 18px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; }
  .card.card-alert { border-color: #f85149; background: #261418; }
  .card .k { font-size: 12px; color: #8b949e; }
  .card .v { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .card .s { font-size: 11px; color: #8b949e; margin-top: 3px; }
  .val-ok { color: #74c69d; }
  .val-warn { color: #f4c430; }
  .val-bad { color: #ff7b72; }
  .players { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 14px; }
  .player-box { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; }
  .player-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
  .player-box h3 { margin: 0; font-size: 14px; }
  .player-toggle { display: flex; gap: 6px; }
  .tab-btn { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 4px 10px; font-size: 12px; cursor: pointer; }
  .tab-btn.active { background: #1f6feb; color: #fff; border-color: #388bfd; }
  video { width: 100%; border-radius: 6px; background: #000; }
  .controls { margin-bottom: 18px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  button { background: #238636; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-size: 13px; }
  button.sec { background: #30363d; }
  .glossary { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; margin-bottom: 18px; }
  .glossary-head { font-size: 13px; color: #8b949e; margin-bottom: 6px; }
  .glossary-sec-info { font-size: 12px; color: #79c0ff; margin: 8px 0 4px; }
  .glossary-sec-warn { font-size: 12px; color: #f4c430; margin: 8px 0 4px; }
  .glossary-sec-bad { font-size: 12px; color: #ff7b72; margin: 8px 0 4px; }
  .pill { display: inline-block; background: #21262d; border: 1px solid #30363d; border-radius: 6px; padding: 3px 8px; margin: 3px; font-size: 12px; }
  .pill-info { border-color: #1f6feb; color: #79c0ff; }
  .pill-warn { border-color: #9e6a03; color: #f4c430; }
  .pill-bad { border-color: #f85149; color: #ff7b72; }
  table { width: 100%; border-collapse: collapse; background: #161b22; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; font-size: 13px; }
  th, td { border-bottom: 1px solid #21262d; padding: 10px; text-align: left; vertical-align: top; }
  th { background: #1c2128; color: #8b949e; white-space: nowrap; }
  .mono { font-family: Consolas, monospace; font-size: 12px; white-space: nowrap; }
  .sub { color: #9aa4b2; font-size: 12px; margin-top: 4px; line-height: 1.4; }
  .muted { color: #6e7681; font-size: 11px; }
  .stag { display: inline-block; background: #21262d; color: #79c0ff; border-radius: 4px; padding: 0 5px; font-size: 11px; margin-right: 4px; }
  .gpill { display: inline-block; background: #1c2433; color: #a5c8ff; border: 1px solid #2d3d56; border-radius: 4px; padding: 1px 5px; font-size: 10px; white-space: nowrap; }
  .review-reason { color: #ffa198; font-size: 11px; max-width: 220px; word-break: break-word; }
  tr.row-review { background: #1f1417; }
  .ts-link { color: #58a6ff; text-decoration: none; }
  .ts-link:hover { text-decoration: underline; }
  .subcard { background: #0d1117; border: 1px solid #262c36; border-radius: 6px; padding: 4px 7px; margin-bottom: 4px; font-size: 12px; line-height: 1.4; }
  .subcard.card-warn { border-color: #9e6a03; }
  .card-ts { color: #79c0ff; font-size: 11px; }
  .card-zh { color: #f0f6fc; font-weight: 600; }
  .card-en { color: #a5b4cb; font-size: 11px; margin-top: 2px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 600; }
  .badge.ok { background: #1b4332; color: #74c69d; }
  .badge.info { background: #12334d; color: #79c0ff; }
  .badge.warn { background: #4d3800; color: #f4c430; }
  .badge.bad { background: #5c1919; color: #ff7b72; }
  .human-edit-warnings { background: #261418; border: 1px solid #f85149; border-radius: 10px; padding: 12px 16px; margin-top: 18px; }
  .human-edit-warnings h2 { margin: 0 0 8px; font-size: 15px; color: #ff7b72; }
  .human-edit-warnings ul { margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.5; }
</style>
</head>
<body>
  <h1>${video_title} — [${chunk_id}] ${chunk_title}</h1>
  <div class="meta">原片区间：${source_start_hms} → ${source_end_hms} | ASR: ${asr_model} | TTS: ${voice} | BGM: ${bgm_mode}${bgm_meta_str}${audio_meta_str}${enc_meta_str} | 原片/成片时长差：${src_delta_ms} ms | 成片音画差：${av_delta_ms} ms</div>

  <div class="grid">
    <div class="card"><div class="k">平均填满率 (fill%)</div><div class="v ${fill_card_cls}">${avg_fill_pct}%</div><div class="s">最低单句 ${min_fill_pct}% · 共 ${cue_count} 句</div></div>
    <div class="card"><div class="k">欠窗 / 嘴动无声预警</div><div class="v ${underflow_card_cls}">${underflow_cues}</div><div class="s">fill &lt; 82% 且余白 &gt; 500ms</div></div>
    <div class="card"><div class="k">超窗 / 重叠 / 截尾</div><div class="v">${overflow_cues} / ${overlap_cues} / ${truncated_tail_cues}</div><div class="s">Homura 改写 ${homura_rewritten_cues} 句${slid_sub_str}</div></div>
    <div class="card"><div class="k">平均 / 最高语速</div><div class="v">${avg_tempo}x / ${max_tempo}x</div><div class="s">≤1.0x ${pct_no_speedup}% · ≤1.15x ${pct_within_1_15x}%</div></div>
    <div class="card"><div class="k">单行字幕条数 (最大行宽)</div><div class="v ${width_card_cls}">${single_line_card_count} 条 (${max_zh_card_width}字)</div><div class="s">严格单行不折行 (WrapStyle=2)</div></div>
    ${review_alert_card_html}
    ${hard_violation_card_html}
    ${llm_card_html}
  </div>

  <div class="players">
    <div class="player-box">
      <div class="player-head"><h3>${orig_head_label}</h3></div>
      <video id="vOrig" controls src="${orig_video_src}"></video>
    </div>
    <div class="player-box">
      <div class="player-head">
        <h3 id="dubTitle">中文配音 + 硬字幕成片 (${sub_src_name})</h3>
        ${toggle_html}
      </div>
      <video id="vDub" controls src="${sub_src_name}"></video>
    </div>
  </div>
  <div class="controls">
    <button onclick="syncPlay()">同步播放（成片有声 / 原片静音对照）</button>
    <button class="sec" onclick="syncPause()">全部暂停</button>
    <button class="sec" onclick="swapMute()">切换听原声 / 听配音</button>
  </div>

  <div class="glossary">
    <div class="glossary-head">全片共享术语表（作用域：${glossary_scope}${glossary_frozen_badge} · 指纹：${glossary_fingerprint} · 风格：${glossary_style}）</div>
    ${glossary_pills}
    ${term_notes_html}
    ${hard_violations_html}
    ${tier1_repairs_html}
    ${soft_warnings_html}
    ${term_conflicts_html}
  </div>

  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>配音时间轴</th>
        <th>英文 (en_clean)</th>
        <th>初译 → 反思润色 → 最终定稿</th>
        <th>单行字幕切屏卡片预览</th>
        <th>fill% / 时长</th>
        <th>语速</th>
        <th>状态</th>
      </tr>
    </thead>
    <tbody>
      ${rows_html}
    </tbody>
  </table>

<script>
const vOrig = document.getElementById('vOrig');
const vDub = document.getElementById('vDub');
const origOffset = ${orig_offset_s};
function syncPlay() {
  vOrig.currentTime = origOffset + vDub.currentTime;
  vOrig.muted = true;
  vDub.muted = false;
  vOrig.play();
  vDub.play();
}
function syncPause() {
  vOrig.pause();
  vDub.pause();
}
function swapMute() {
  vOrig.muted = !vOrig.muted;
  vDub.muted = !vDub.muted;
}
function seekBoth(ms) {
  const t = Math.max(0, ms / 1000.0);
  vOrig.currentTime = origOffset + t;
  vDub.currentTime = t;
  vOrig.muted = true;
  vDub.muted = false;
  vOrig.play();
  vDub.play();
}
function switchDubTrack(filename, btnId) {
  const curTime = vDub.currentTime || 0;
  const wasPlaying = !vDub.paused;
  const wasMuted = vDub.muted;
  vDub.src = filename;
  vDub.muted = wasMuted;
  vDub.addEventListener('loadedmetadata', function onMeta() {
    vDub.removeEventListener('loadedmetadata', onMeta);
    vDub.currentTime = curTime;
    if (wasPlaying) {
      vDub.play();
    }
  });
  const titleEl = document.getElementById('dubTitle');
  if (titleEl) {
    titleEl.textContent = '中文配音 + 硬字幕成片 (' + filename + ')';
  }
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  const activeBtn = document.getElementById(btnId);
  if (activeBtn) {
    activeBtn.classList.add('active');
  }
}
</script>
${human_warnings_html}</body>
</html>
