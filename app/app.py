# =====================================================================
# app.py  —  Flask front end for the Afghanistan Humanitarian Assistant.
# Serves the chat UI and proxies /ask to pipeline.ask().
# Run by gunicorn on port 7860 (see Dockerfile). No ngrok, no Colab.
# =====================================================================
from flask import Flask, request, jsonify, Response
import pipeline                    # importing pipeline.py runs all setup (load data + embeddings)
from pipeline import ask

app = Flask(__name__)

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Afghanistan Humanitarian Data Assistant</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
:root{--bg:#f4f4f2;--accent:#007A36;--accent2:#005c29;--red:#D32011;--user:#007A36;--txt:#141414;
--mut:#6b6b6b;--line:#e6e4df;--tip:#f0f7f2;--tipbd:#bfe0cc;--panel:#ffffff}
*{box-sizing:border-box}html,body{height:100%}
body{margin:0;font-family:system-ui,'Segoe UI',Arial;background:var(--bg);color:var(--txt);display:flex;flex-direction:column}
header{position:relative;background:linear-gradient(135deg,#141414 0%,#6e1410 54%,#04331c 100%);color:#fff;
padding:14px 22px;display:flex;align-items:center;gap:14px;box-shadow:0 2px 10px rgba(0,0,0,.25)}
header::after{content:"";position:absolute;left:0;right:0;bottom:0;height:4px;
background:linear-gradient(90deg,#141414 0 33.33%,#D32011 33.33% 66.66%,#007A36 66.66% 100%)}
.logo{height:44px;width:auto;display:flex;align-items:center;filter:drop-shadow(0 1px 2px rgba(0,0,0,.45))}
.logo svg{height:44px;width:auto;display:block}
header .t{font-weight:700;font-size:18px;line-height:1.1}header .s{font-size:12px;opacity:.9}
header .grow{flex:1}
button.ghost{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.35);color:#fff;
padding:8px 13px;border-radius:9px;cursor:pointer;font-size:13px;font-weight:500}
button.ghost:hover{background:rgba(255,255,255,.3)}
#wrap{flex:1;overflow-y:auto}#chat{max-width:880px;margin:0 auto;padding:22px 16px 140px}
.msg{margin:16px 0;display:flex;gap:10px;align-items:flex-end;animation:fade .25s ease}
.msg.u{justify-content:flex-end}@keyframes fade{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.av{width:34px;height:34px;border-radius:50%;flex:0 0 34px;display:flex;align-items:center;justify-content:center;font-size:17px;
background:linear-gradient(135deg,#007A36,#0a9e4b);color:#fff;box-shadow:0 2px 5px rgba(0,122,54,.3)}
.bubble{max-width:80%;padding:13px 17px;border-radius:18px;line-height:1.55;font-size:15px;box-shadow:0 2px 6px rgba(15,23,42,.06)}
.u .bubble{background:var(--user);color:#fff;border-bottom-right-radius:5px}
.b .bubble{background:var(--panel);border:1px solid var(--line);border-bottom-left-radius:5px}
.b .bubble h2,.b .bubble h3{margin:.55em 0 .3em;font-size:1.02em;color:var(--accent2)}
.b .bubble table{border-collapse:collapse;margin:8px 0;font-size:13px;width:100%}
.b .bubble td,.b .bubble th{border:1px solid var(--line);padding:6px 9px;text-align:left}.b .bubble th{background:#f0f7f2}
.b .bubble ul{margin:.3em 0;padding-left:1.2em}
.meta{font-size:11px;color:var(--mut);margin-top:9px;border-top:1px dashed var(--line);padding-top:6px}
.log{margin-top:9px;border-top:1px dashed var(--line);padding-top:6px}
.log-t{font-size:11.5px;color:var(--accent);cursor:pointer;font-weight:600;user-select:none}
.log-t:hover{text-decoration:underline}
.log-p{margin-top:6px;font-size:12px;color:var(--mut);background:#f6f8f6;border:1px solid var(--line);border-radius:8px;padding:9px 11px;line-height:1.6}
.log-p b{color:#3a3a3a}
.badge{display:inline-block;background:#d8ede0;color:#005c29;border-radius:6px;padding:1px 8px;font-weight:600;margin-right:6px}
.tip{background:var(--tip);border:1px solid var(--tipbd);border-radius:16px;padding:18px 20px;font-size:14.5px;line-height:1.6;box-shadow:0 2px 8px rgba(0,122,54,.06)}
.tip b{color:var(--accent2)}.tip code{background:#fff;border:1px solid var(--tipbd);border-radius:5px;padding:1px 6px;font-size:12.5px}
.langs{display:flex;gap:8px;margin:10px 0 2px;flex-wrap:wrap;align-items:center}
.lang{background:#fff;border:1px solid var(--tipbd);color:var(--accent2);border-radius:20px;padding:4px 12px;font-size:12.5px;font-weight:600}
.chips{display:flex;flex-wrap:wrap;gap:9px;margin-top:14px}
.chip{background:#fff;border:1px solid var(--line);border-radius:22px;padding:8px 14px;font-size:13px;cursor:pointer;color:var(--accent2);transition:.15s}
.chip:hover{background:#eef7f1;border-color:var(--accent);transform:translateY(-1px)}
.spin{color:var(--mut);font-style:italic}
#bar{position:fixed;bottom:0;left:0;right:0;background:var(--panel);border-top:1px solid var(--line);padding:13px;box-shadow:0 -2px 10px rgba(15,23,42,.05)}
#barin{max-width:880px;margin:0 auto;display:flex;gap:10px}
#q{flex:1;padding:14px 16px;border-radius:13px;border:1px solid var(--line);font-size:15px;outline:none;transition:.15s}
#q:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(0,122,54,.16)}
#send{padding:0 24px;border:0;border-radius:13px;background:var(--accent);color:#fff;font-weight:600;cursor:pointer;font-size:15px}
#send:hover{background:var(--accent2)}#send:disabled{opacity:.5;cursor:default}
.foot{max-width:880px;margin:7px auto 0;font-size:11px;color:var(--mut);text-align:center}
.fcount{display:inline-block;min-width:17px;padding:0 5px;border-radius:9px;background:var(--red);color:#fff;font-size:11px;font-weight:700;text-align:center;margin-left:5px}
.flagpanel{position:fixed;top:70px;right:14px;width:352px;max-height:64vh;overflow-y:auto;background:var(--panel);
border:1px solid var(--line);border-radius:12px;box-shadow:0 10px 30px rgba(0,0,0,.18);padding:13px 15px;display:none;z-index:60}
.flagpanel h4{margin:0 0 4px;font-size:14px;color:var(--txt)}
.flagpanel .sub{color:var(--mut);font-size:11.5px;margin-bottom:8px;line-height:1.4}
.flagpanel .empty{color:var(--mut);font-size:13px;padding:6px 0}
.fitem{border-top:1px solid var(--line);padding:9px 0;font-size:12.5px}
.fitem:first-of-type{border-top:0}
.fitem .fq{color:var(--txt);font-weight:600;margin-bottom:2px}
.fitem .fwhen{color:var(--mut);font-size:11px;font-weight:400;margin-left:4px}
.ftag{display:inline-block;border-radius:5px;padding:1px 7px;font-size:11px;font-weight:600;margin:3px 5px 1px 0}
.ftag.untraceable{background:#fde7d6;color:#8a4b00}
.ftag.implausible{background:#fde0e0;color:#a01313}
.fhead{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:2px}
.fexport{background:var(--accent);color:#fff;border:0;border-radius:7px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer}
.fexport:hover{background:var(--accent2)}.fexport:disabled{opacity:.45;cursor:default}
.fmeta{color:var(--mut);font-size:11px;margin:1px 0 4px}
.frow{margin:4px 0}
.fctx{color:#444;font-size:11.5px;margin:3px 0 0;padding-left:8px;border-left:2px solid var(--line);line-height:1.45}
</style></head><body>
<header><span class="logo"><svg viewBox="0 0 100 78.2" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Map of Afghanistan in national flag colours"><defs><clipPath id="afg"><path d="M39.78,12.37 L45.17,12.65 L49.92,14.27 L51.84,15.2 L56.39,12.74 L58.51,14.22 L60.54,10.72 L64.3,10.88 L65.26,9.75 L65.93,6.66 L68.64,4.0 L72.04,5.74 L71.36,8.08 L73.26,8.45 L72.67,14.88 L75.16,17.39 L77.35,15.78 L80.15,15.02 L84.06,11.59 L88.39,12.15 L94.88,12.17 L96.0,14.36 L92.34,15.22 L89.14,16.64 L81.93,17.53 L75.17,19.13 L71.5,22.47 L72.99,25.71 L73.71,29.52 L70.58,32.74 L70.84,35.68 L69.11,38.44 L63.13,38.2 L65.6,43.27 L61.6,45.2 L58.93,49.83 L59.27,54.42 L56.81,56.58 L54.49,55.86 L49.68,56.86 L48.99,59.01 L44.31,58.99 L40.81,63.33 L40.59,69.84 L32.41,73.03 L28.04,72.35 L26.76,74.03 L23.0,73.06 L16.71,74.2 L6.17,70.29 L11.88,63.35 L11.36,58.42 L6.6,57.13 L6.11,52.27 L4.05,46.15 L6.74,41.96 L4.0,40.83 L5.73,35.26 L8.29,25.72 L14.7,28.62 L19.45,27.6 L20.76,24.13 L25.72,22.98 L29.27,20.65 L30.52,14.53 L35.82,13.04 L36.81,10.32 L39.78,12.37 Z"/></clipPath></defs><g clip-path="url(#afg)"><rect x="0" y="0" width="28.66" height="78.2" fill="#141414"/><rect x="28.66" y="0" width="18.79" height="78.2" fill="#D32011"/><rect x="47.45" y="0" width="52.55" height="78.2" fill="#007A36"/></g><path d="M39.78,12.37 L45.17,12.65 L49.92,14.27 L51.84,15.2 L56.39,12.74 L58.51,14.22 L60.54,10.72 L64.3,10.88 L65.26,9.75 L65.93,6.66 L68.64,4.0 L72.04,5.74 L71.36,8.08 L73.26,8.45 L72.67,14.88 L75.16,17.39 L77.35,15.78 L80.15,15.02 L84.06,11.59 L88.39,12.15 L94.88,12.17 L96.0,14.36 L92.34,15.22 L89.14,16.64 L81.93,17.53 L75.17,19.13 L71.5,22.47 L72.99,25.71 L73.71,29.52 L70.58,32.74 L70.84,35.68 L69.11,38.44 L63.13,38.2 L65.6,43.27 L61.6,45.2 L58.93,49.83 L59.27,54.42 L56.81,56.58 L54.49,55.86 L49.68,56.86 L48.99,59.01 L44.31,58.99 L40.81,63.33 L40.59,69.84 L32.41,73.03 L28.04,72.35 L26.76,74.03 L23.0,73.06 L16.71,74.2 L6.17,70.29 L11.88,63.35 L11.36,58.42 L6.6,57.13 L6.11,52.27 L4.05,46.15 L6.74,41.96 L4.0,40.83 L5.73,35.26 L8.29,25.72 L14.7,28.62 L19.45,27.6 L20.76,24.13 L25.72,22.98 L29.27,20.65 L30.52,14.53 L35.82,13.04 L36.81,10.32 L39.78,12.37 Z" fill="none" stroke="#ffffff" stroke-width="1.5" stroke-linejoin="round"/></svg></span>
  <div><div class="t">Afghanistan Humanitarian Data Assistant</div>
  <div class="s">Grounded answers from OCHA · UNHCR · WFP · IPC · ACLED · IOM datasets and reports</div></div>
  <div class="grow"></div>
  <button class="ghost" id="flagsBtn" onclick="toggleFlags()">⚑ Flags<span id="fcount" class="fcount" style="display:none">0</span></button>
  <button class="ghost" onclick="clearChat()">↺ Clear chat</button></header>
<div id="flagPanel" class="flagpanel">
  <div class="fhead"><h4>⚑ Flagged figures</h4>
    <button class="fexport" id="fexport" onclick="downloadFlags()" disabled>⬇ Export</button></div>
  <div class="sub">Figures the verifier could not trace to the data behind the answer. Review and fix over time.</div>
  <div id="flagBody"><div class="empty">Nothing flagged yet.</div></div>
</div>
<div id="wrap"><div id="chat"></div></div>
<div id="bar"><div id="barin">
  <input id="q" placeholder="Ask your question here..." autofocus>
  <button id="send" onclick="go()">Send</button></div>
  <div class="foot">Answers come only from the underlying data. Reports can take a minute or two to generate.</div></div>
<script>
const chat=document.getElementById('chat'),q=document.getElementById('q'),send=document.getElementById('send'),wrap=document.getElementById('wrap');
let HISTORY=[];
let FLAGS=[];
function scroll(){wrap.scrollTop=wrap.scrollHeight;}
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function welcome(){
  chat.innerHTML='';
  const html='<div class="tip">👋 <b>Welcome.</b> I answer questions about Afghanistan\'s humanitarian situation, '
    +'people in need, displacement, refugees, funding, food security, health, conflict, disasters and the aid response, '
    +'using official datasets and humanitarian reports.'
    +'<div class="langs"><span>🌐 Chat with me in:</span><span class="lang">English</span><span class="lang">دری · Dari</span><span class="lang">پښتو · Pashto</span></div>'
    +'<div style="margin-top:12px">💡 <b>Tip: be specific for a precise answer.</b> Include the <b>place</b> (province/district) and the <b>year or period</b>.</div>'
    +'<div class="chips" id="chips"></div></div>';
  const b=add('b',html,null,true);const c=b.querySelector('#chips');
  EXAMPLES.forEach(t=>{const s=document.createElement('span');s.className='chip';s.textContent=t;s.onclick=()=>go(t);c.appendChild(s);});
}
function add(cls,html){
  const m=document.createElement('div');m.className='msg '+cls;
  if(cls==='b'){const a=document.createElement('div');a.className='av';a.textContent='🤖';m.appendChild(a);}
  const b=document.createElement('div');b.className='bubble';b.setAttribute('dir','auto');b.innerHTML=html;m.appendChild(b);
  chat.appendChild(m);scroll();return b;
}
function clearChat(){HISTORY=[];FLAGS=[];updateFlagBadge();renderFlags();
  document.getElementById('flagPanel').style.display='none';welcome();q.focus();}
function fmtNum(n){const x=Number(n);return isFinite(x)?x.toLocaleString():String(n);}
function recordFlags(query,d){
  let items;
  if(d.flag_details&&d.flag_details.length){
    items=d.flag_details.map(f=>({t:f.kind||'untraceable',n:f.value,ctx:f.context||''}));
  }else{
    items=[...(d.untraceable||[]).map(n=>({t:'untraceable',n,ctx:''})),
           ...(d.implausible||[]).map(n=>({t:'implausible',n,ctx:''}))];
  }
  if(!items.length)return;
  FLAGS.push({q:query,when:new Date(),route:d.route||'',datasets:d.datasets||[],sources:d.sources||[],items});
  updateFlagBadge();renderFlags();
}
function updateFlagBadge(){
  const c=FLAGS.reduce((s,f)=>s+f.items.length,0),el=document.getElementById('fcount');
  el.textContent=c;el.style.display=c?'inline-block':'none';
  const ex=document.getElementById('fexport');if(ex)ex.disabled=!c;
}
function toggleFlags(){
  const p=document.getElementById('flagPanel');
  p.style.display=(p.style.display==='block')?'none':'block';
}
function renderFlags(){
  const body=document.getElementById('flagBody');
  if(!FLAGS.length){body.innerHTML='<div class="empty">Nothing flagged yet.</div>';return;}
  body.innerHTML=FLAGS.slice().reverse().map(f=>{
    const t=f.when.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
    const meta=[f.route,(f.datasets||[]).join(', ')].filter(Boolean).join(' · ');
    const rows=f.items.map(i=>
      '<div class="frow"><span class="ftag '+i.t+'">'+i.t+': '+fmtNum(i.n)+'</span>'+
      (i.ctx?'<div class="fctx">'+esc(i.ctx)+'</div>':'')+'</div>').join('');
    return '<div class="fitem"><div class="fq">'+esc(f.q)+'<span class="fwhen">· '+t+'</span></div>'+
           (meta?'<div class="fmeta">'+esc(meta)+'</div>':'')+rows+'</div>';
  }).join('');
}
function downloadFlags(){
  if(!FLAGS.length)return;
  const rows=[];
  FLAGS.forEach(f=>f.items.forEach(i=>rows.push({
    time:f.when.toISOString(),question:f.q,route:f.route,
    datasets:(f.datasets||[]).join('; '),sources:(f.sources||[]).join('; '),
    type:i.t,value:i.n,context:i.ctx})));
  const blob=new Blob([JSON.stringify(rows,null,2)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);
  a.download='flag_log_'+new Date().toISOString().slice(0,19).replace(/[:T]/g,'-')+'.json';
  a.click();URL.revokeObjectURL(a.href);
}
q.addEventListener('keydown',e=>{if(e.key==='Enter')go();});
async function go(preset){
  const text=(preset||q.value).trim();if(!text)return;
  add('u',esc(text));if(!preset)q.value='';send.disabled=true;
  const wait=add('b','<span class="spin">Thinking… (reports can take a minute or two)</span>');
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
                                body:JSON.stringify({question:text,history:HISTORY.slice(-3)})});
    const d=await r.json();
    if(d.error){wait.innerHTML='<span style="color:#dc2626">Error: '+esc(d.error)+'</span>';}
    else{
      wait.innerHTML=marked.parse(d.answer||'(no answer)');
      recordFlags(text,d);
      if(d.route&&d.route!=='GREETING'&&((d.sources&&d.sources.length)||(d.datasets&&d.datasets.length))){
        const det=document.createElement('div');det.className='log';
        const tog=document.createElement('span');tog.className='log-t';tog.textContent='🔍 View source';
        const pan=document.createElement('div');pan.className='log-p';pan.style.display='none';
        let h='<div><b>Answer type:</b> '+esc(d.route)+'</div>';
        if(d.datasets&&d.datasets.length)h+='<div><b>Dataset(s):</b> '+esc(d.datasets.join(', '))+'</div>';
        if(d.sources&&d.sources.length)h+='<div><b>Source:</b> '+esc(d.sources.join(', '))+'</div>';
        pan.innerHTML=h;
        tog.onclick=()=>{const open=pan.style.display==='none';pan.style.display=open?'block':'none';
                         tog.textContent=open?'✕ Hide source':'🔍 View source';};
        det.appendChild(tog);det.appendChild(pan);wait.appendChild(det);
      }
      if(d.route!=='GREETING'&&d.route!=='OUT_OF_SCOPE'){HISTORY.push({q:text,a:d.answer});}
    }
  }catch(e){wait.innerHTML='<span style="color:#dc2626">Request failed: '+esc(''+e)+'</span>';}
  send.disabled=false;q.focus();scroll();
}
welcome();
</script></body></html>"""

@app.route("/")
def home():
    return Response(PAGE, mimetype="text/html")

@app.route("/ask", methods=["POST"])
def ask_endpoint():
    data = request.get_json(silent=True) or {}
    q = (data.get("question") or "").strip()
    hist = [(h.get("q", ""), h.get("a", "")) for h in (data.get("history") or []) if isinstance(h, dict)]
    if not q:
        return jsonify({"error": "empty question"}), 400
    try:
        out = ask(q, history=hist)
        return jsonify({"answer": out.get("answer", ""), "route": out.get("route", ""),
                        "sources":  out.get("sources") or [],
                        "datasets": out.get("datasets") or [],
                        "untraceable": out.get("untraceable") or [],
                        "implausible": out.get("implausible") or [],
                        "flag_details": out.get("flag_details") or []})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    # Confirms both the embeddings and the datasets loaded at startup.
    try:
        chunks   = len(getattr(pipeline, "_CHUNKS", []))
        vectors  = int(getattr(pipeline, "_UNIT").shape[0]) if hasattr(pipeline, "_UNIT") else 0
        catalog  = len(getattr(pipeline, "CATALOG", {}))
        csv_frames   = len(getattr(pipeline, "frames", {}))
        excel_frames = len(getattr(pipeline, "excel_frames", {}))
        emb_files    = len(set(getattr(pipeline, "_FILES", [])))
        ok = chunks > 0 and vectors == chunks and catalog > 0 and (csv_frames + excel_frames) > 0
        return jsonify({
            "status": "ok" if ok else "degraded",
            "embeddings": {"chunks": chunks, "vectors": vectors, "distinct_files": emb_files},
            "datasets": {"catalog_entries": catalog,
                         "csv_frames": csv_frames, "excel_frames": excel_frames},
        }), (200 if ok else 503)
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


if __name__ == "__main__":
    # Local testing only; in the Space, gunicorn serves `app` on 7860.
    app.run(host="0.0.0.0", port=7860)
