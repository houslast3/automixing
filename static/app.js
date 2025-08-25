let AC; // AudioContext
let tracks = []; // {filename, type, gainDb, mute, solo, buffer, gainNode, source}
let playing = false;
let pinkNoiseNode = null;
let pinkOn = false;

const el = (q)=>document.querySelector(q);
const trackListEl = el('#trackList');

async function fetchJSON(url, opts){
  const res = await fetch(url, opts);
  if(!res.ok) throw new Error('HTTP '+res.status);
  return res.json();
}

function ensureAC(){
  if(!AC){ AC = new (window.AudioContext||window.webkitAudioContext)(); }
}

function dbToGain(db){ return Math.pow(10, db/20); }

async function loadFiles(){
  const data = await fetchJSON('/api/files');
  tracks = (data.stems||[]).map(s => ({
    filename: s.filename,
    type: s.type,
    gainDb: s.gain_db||0,
    mute: !!s.mute,
    solo: !!s.solo,
    buffer: null,
    gainNode: null,
    source: null,
  }));
  renderTracks();
}

function renderTracks(){
  trackListEl.innerHTML = '';
  tracks.forEach((t, idx)=>{
    const row = document.createElement('div');
    row.className = 'track';
    row.dataset.filename = t.filename; // torna disponível para attachDeleteHandlers()
    row.innerHTML = `
      <div class="name">${t.filename}</div>
      <select class="badge select" data-idx="${idx}">
        ${['lead','lead_high','vocal','bass','bass_sub','kick','snare','hihat','pad','piano','guitar','drums','perc','fx','ambience','other'].map(opt=>`<option ${opt===t.type?'selected':''} value="${opt}">${opt}</option>`).join('')}
      </select>
      <input type="range" min="-24" max="+12" step="0.5" value="${t.gainDb}" data-idx="${idx}" />
      <button class="mute" data-idx="${idx}">${t.mute?'Unmute':'Mute'}</button>
      <button class="solo" data-idx="${idx}">${t.solo?'Unsolo':'Solo'}</button>
    `;
    // events
    row.querySelector('select').addEventListener('change', async (e)=>{
      const type = e.target.value;
      t.type = type;
      const form = new FormData();
      form.append('filename', t.filename);
      form.append('stem_type', type);
      try{ await fetchJSON('/api/update-metadata', {method:'POST', body: form}); }catch(err){ console.error(err); }
    });
    row.querySelector('input[type=range]').addEventListener('input', (e)=>{
      const val = parseFloat(e.target.value);
      t.gainDb = val;
      if(t.gainNode) t.gainNode.gain.value = t.mute?0:dbToGain(val);
    });
    row.querySelector('.mute').addEventListener('click', ()=>{
      t.mute = !t.mute;
      row.querySelector('.mute').textContent = t.mute?'Unmute':'Mute';
      if(t.gainNode) t.gainNode.gain.value = t.mute?0:dbToGain(t.gainDb);
    });
    row.querySelector('.solo').addEventListener('click', ()=>{
      t.solo = !t.solo;
      row.querySelector('.solo').textContent = t.solo?'Unsolo':'Solo';
      applySoloMute();
    });
    trackListEl.appendChild(row);
  });
}

function applySoloMute(){
  const anySolo = tracks.some(t=>t.solo);
  tracks.forEach(t=>{
    const effectiveMute = anySolo ? !t.solo : t.mute;
    if(t.gainNode) t.gainNode.gain.value = effectiveMute?0:dbToGain(t.gainDb);
  });
}

async function fetchAndDecodeTrack(t){
  ensureAC();
  if(t.buffer) return t.buffer;
  const res = await fetch(`/api/audio/${encodeURIComponent(t.filename)}`);
  const arr = await res.arrayBuffer();
  t.buffer = await AC.decodeAudioData(arr);
  return t.buffer;
}

async function startPlayback(){
  ensureAC();
  if(playing) return;
  // stop existing nodes
  stopPlayback();

  // build graph
  for(const t of tracks){
    const buf = await fetchAndDecodeTrack(t);
    const src = AC.createBufferSource();
    src.buffer = buf;
    const g = AC.createGain();
    g.gain.value = t.mute?0:dbToGain(t.gainDb);
    src.connect(g).connect(AC.destination);
    src.start();
    t.source = src;
    t.gainNode = g;
  }
  applySoloMute();
  playing = true;
}

function stopPlayback(){
  tracks.forEach(t=>{ try{ t.source && t.source.stop(); }catch(_){} t.source=null; });
  playing = false;
}

function togglePinkNoise(){
  ensureAC();
  if(pinkOn){
    if(pinkNoiseNode){ try{ pinkNoiseNode.stop(); }catch(_){} pinkNoiseNode.disconnect(); pinkNoiseNode=null; }
    pinkOn = false; el('#pinkNoise').textContent = 'Ruído Rosa: OFF';
    return;
  }
  // create pink noise buffer
  const duration = 5; // seconds (looped)
  const len = duration * AC.sampleRate;
  const buffer = AC.createBuffer(1, len, AC.sampleRate);
  const data = buffer.getChannelData(0);
  // Voss-McCartney algorithm approximation
  const rows = 16; const maxKey = 1<<rows; let key = 0; const white = new Array(rows).fill(0); let sum=0;
  for(let i=0;i<len;i++){
    const lastKey = key; key++; const diff = lastKey ^ key;
    for(let j=0;j<rows;j++){
      if(diff & (1<<j)){
        sum -= white[j];
        white[j] = Math.random()*2-1;
        sum += white[j];
      }
    }
    data[i] = sum / rows;
  }
  // Normalize and lower level
  let peak = 0; for(let i=0;i<len;i++) peak = Math.max(peak, Math.abs(data[i]));
  for(let i=0;i<len;i++) data[i] = (data[i]/(peak||1))*0.2; // around -14 dBFS

  const src = AC.createBufferSource();
  src.buffer = buffer; src.loop = true; src.connect(AC.destination); src.start();
  pinkNoiseNode = src; pinkOn = true; el('#pinkNoise').textContent = 'Ruído Rosa: ON';
}

async function doUpload(files){
  const form = new FormData();
  for(const f of files){ form.append('files', f); }
  await fetchJSON('/api/upload', {method:'POST', body: form});
  await loadFiles();
}

function setupUpload(){
  const dz = el('#dropzone');
  const fi = el('#fileInput');
  dz.addEventListener('click', ()=> fi.click());
  fi.addEventListener('change', (e)=> doUpload(e.target.files));
  dz.addEventListener('dragover', (e)=>{ e.preventDefault(); dz.style.borderColor = '#4ea1ff'; });
  dz.addEventListener('dragleave', ()=>{ dz.style.borderColor = '#2b3242'; });
  dz.addEventListener('drop', (e)=>{ e.preventDefault(); dz.style.borderColor = '#2b3242'; doUpload(e.dataTransfer.files); });
}

function showLoading(text){ const ov = el('#loadingOverlay'); const lt = el('#loadingText'); if(lt) lt.textContent = text||'Processando...'; ov.style.display='flex'; }
function hideLoading(){ const ov = el('#loadingOverlay'); ov.style.display='none'; }
function clearLog(){ const p = el('#debugLog'); if(p) p.textContent=''; }
function appendLog(lines){ const p = el('#debugLog'); if(!p||!lines) return; if(Array.isArray(lines)) { lines.forEach(l=> p.textContent += l+'\n'); } else { p.textContent += lines+'\n'; } p.scrollTop = p.scrollHeight; }
async function applyEQ(zip){
  const form = new FormData(); form.append('zipar', !!zip);
  clearLog(); showLoading('Aplicando EQ em stems...');
  try{
    const res = await fetchJSON('/api/process/eq', {method:'POST', body: form});
    if(res.logs) appendLog(res.logs);
    if(zip && res.zip){ window.location = '/api/download/stems_eq'; }
  }catch(err){ appendLog('ERRO EQ: '+err.message); }
  finally{ hideLoading(); }
}

async function makeMix(){
  const gains = {}; tracks.forEach(t=> gains[t.filename] = t.gainDb||0);
  const form = new FormData(); form.append('use_processed', 'true'); form.append('gains_json', JSON.stringify(gains));
  clearLog(); showLoading('Gerando MIX...');
  try{
    const res = await fetchJSON('/api/mix', {method:'POST', body: form});
    if(res.logs) appendLog(res.logs);
    if(res.mix){ const a = el('#mixLink'); a.href = '/api/download/mix'; a.style.display='inline-block'; }
  }catch(err){ appendLog('ERRO MIX: '+err.message); }
  finally{ hideLoading(); }
}

async function makeMaster(){
  const plat = el('#platform').value;
  const form = new FormData(); form.append('target_platform', plat);
  clearLog(); showLoading('Masterizando...');
  try{
    const res = await fetchJSON('/api/master', {method:'POST', body: form});
    if(res.logs) appendLog(res.logs);
    if(res.master){ const a = el('#masterLink'); a.href = '/api/download/master'; a.style.display='inline-block'; }
  }catch(err){ appendLog('ERRO MASTER: '+err.message); }
  finally{ hideLoading(); }
}

async function runFullPipeline(zip){
  const form = new FormData(); form.append('zipar', !!zip);
  clearLog(); showLoading('Executando pipeline completo...');
  try{
    const res = await fetchJSON('/api/process/full', {method:'POST', body: form});
    if(res.logs) appendLog(res.logs);
    if(zip && res.zip){ window.location = '/api/download/stems_full'; }
  }catch(err){ appendLog('ERRO PIPELINE: '+err.message); }
  finally{ hideLoading(); }
}

function setupControls(){
  el('#playAll').addEventListener('click', startPlayback);
  el('#stopAll').addEventListener('click', stopPlayback);
  el('#pinkNoise').addEventListener('click', togglePinkNoise);
  el('#refreshBtn').addEventListener('click', loadFiles);
  el('#eqBtn').addEventListener('click', ()=> applyEQ(false));
  el('#zipEqBtn').addEventListener('click', ()=> applyEQ(true));
  const fb = el('#fullBtn'); if(fb) fb.addEventListener('click', ()=> runFullPipeline(false));
  const zfb = el('#zipFullBtn'); if(zfb) zfb.addEventListener('click', ()=> runFullPipeline(true));
  el('#mixBtn').addEventListener('click', makeMix);
  el('#masterBtn').addEventListener('click', makeMaster);
}

window.addEventListener('DOMContentLoaded', ()=>{ setupUpload(); setupControls(); loadFiles(); });

async function apiDeleteFile(filename){
  const res = await fetch(`/api/delete/${encodeURIComponent(filename)}`, { method: 'DELETE' });
  if(!res.ok){
    const t = await res.text();
    throw new Error(`Falha ao deletar ${filename}: ${t}`);
  }
  return res.json();
}

async function apiClearAll(){
  const res = await fetch('/api/clear-all', { method: 'DELETE' });
  if(!res.ok){
    const t = await res.text();
    throw new Error(`Falha ao limpar: ${t}`);
  }
  return res.json();
}

function attachDeleteHandlers(){
  const list = document.getElementById('trackList');
  if(!list) return;
  list.querySelectorAll('.track').forEach(card => {
    const filename = card.dataset.filename;
    let delBtn = card.querySelector('.delete-btn');
    if(!delBtn){
      delBtn = document.createElement('button');
      delBtn.className = 'delete-btn';
      delBtn.title = 'Remover arquivo';
      delBtn.textContent = '×';
      const nameEl = card.querySelector('.name') || card;
      nameEl.appendChild(delBtn);
    }
    delBtn.onclick = async (e) => {
      e.stopPropagation();
      if(!confirm(`Apagar ${filename}?`)) return;
      try{
        showLoading('Apagando arquivo...');
        await apiDeleteFile(filename);
        await refreshList();
      }catch(err){
        logDebug(err.message || String(err));
      }finally{ hideLoading(); }
    };
  });
}

async function refreshList(){
  // função existente que desenha a lista; ao final chamar attachDeleteHandlers
  if(typeof loadFiles === 'function'){
    await loadFiles();
  }
  attachDeleteHandlers();
}

window.addEventListener('DOMContentLoaded', () => {
  const clearBtn = document.getElementById('btnClearAll');
  if(clearBtn){
    clearBtn.addEventListener('click', async () => {
      if(!confirm('Tem certeza que deseja apagar todos os arquivos?')) return;
      try{
        showLoading('Limpando todos os arquivos...');
        await apiClearAll();
        await refreshList();
        // também limpar links de mix/master
        const mixLink = document.getElementById('mixLink');
        const masterLink = document.getElementById('masterLink');
        if(mixLink){ mixLink.style.display = 'none'; mixLink.href = '#'; }
        if(masterLink){ masterLink.style.display = 'none'; masterLink.href = '#'; }
      }catch(err){
        logDebug(err.message || String(err));
      }finally{ hideLoading(); }
    });
  }

  // Se já houver renderização inicial, garantir botões X
  attachDeleteHandlers();
});

// Integração com render existente: após atualizar trackList, chamar attachDeleteHandlers()
if(typeof renderTracks === 'function'){
  const _renderTracks = renderTracks;
  window.renderTracks = function(){
    const r = _renderTracks.apply(this, arguments);
    attachDeleteHandlers();
    return r;
  };
}