/* ==========================================================================
   app.js — MIMIC Main Studio Controller (Studio HD 100M + Fast 18M)
   Supports multi-take 15–36s voice capture (including numbers & expressive
   scripts), studio mic pre-cleaning, Clarity LSD flow steps, IndexedDB voice
   profiles, playback monitor, history, and .WAV export.
   ========================================================================== */

import { listVoices, saveVoice, deleteVoice } from './db.js';
import {
  SAMPLE_RATE,
  MAX_REF_SECONDS,
  decodeTo24kMono,
  processSpeechPCM,
  concatPCMWithPauses,
  encodeWAV,
  chunkText,
  formatTime,
} from './audio.js';

const GUIDED_SCRIPTS = [
  {
    label: 'SCRIPT 1/4 · NATURAL VOICE',
    text: 'Arthur baked fresh glazed pretzels before dawn, humming a mellow rhythm by the wooden window. Clear voices carry warmth, crisp consonants, and smooth vowels through every quiet pause.',
  },
  {
    label: 'SCRIPT 2/4 · NUMBERS & CONSONANTS',
    text: 'Zero, one, two, three, four, five, six, seven, eight, nine, ten. Twenty-four, sixty-seven, one hundred and eighty-nine, two thousand twenty-six. Crisp numbers and clear endings lock in your voice.',
  },
  {
    label: 'SCRIPT 3/4 · EXPRESSIVE & QUESTIONS',
    text: 'Wait, really? You actually built a voice cloner that runs right inside the browser?! That is genuinely awesome. Speak with a little natural energy, then slow down calmly at the very end.',
  },
  {
    label: 'SCRIPT 4/4 · FULL PHONETICS',
    text: 'The quick brown fox jumps over the lazy dog while five boxing wizards jump quickly. Bright crimson sparks drifted across the quiet midnight studio as she measured the gentle echo of every syllable.',
  },
];

const SAMPLE_PROMPTS = {
  intro: 'Hey, this is my cloned voice running completely inside the browser with Mimic. Pretty wild, right?',
  numbers: 'Testing one, two, three! In twenty twenty-six, forty-two percent of people agreed that three hundred and sixty-five days fly by fast.',
  story: 'The rain tapped softly against the studio glass as the glowing waveform hummed to life in the dark.',
  podcast: 'Welcome back to the show! Today we are testing a real neural voice clone running locally on your own device with zero servers.',
};

const els = {
  tierBtns: [...document.querySelectorAll('.tier-btn[data-tier]')],
  enginePill: document.getElementById('engine-pill'),
  engineStatusText: document.getElementById('engine-status-text'),
  btnLoadEngine: document.getElementById('btn-load-engine'),
  loadBanner: document.getElementById('load-banner'),
  loadLabel: document.getElementById('load-label'),
  loadPercent: document.getElementById('load-percent'),
  loadBar: document.getElementById('load-bar'),
  loadFile: document.getElementById('load-file'),

  chkStudioClean: document.getElementById('chk-studio-clean'),
  scriptLabel: document.getElementById('script-label'),
  scriptText: document.getElementById('script-text'),
  btnNextScript: document.getElementById('btn-next-script'),
  micTimer: document.getElementById('mic-timer'),
  scopeBox: document.getElementById('scope-box'),
  boothScope: document.getElementById('booth-scope'),
  recBadge: document.getElementById('rec-badge'),
  scopeHint: document.getElementById('scope-hint'),
  vuFill: document.getElementById('vu-fill'),
  takesBar: document.getElementById('takes-bar'),
  takesChips: document.getElementById('takes-chips'),
  btnClearTakes: document.getElementById('btn-clear-takes'),
  btnRecord: document.getElementById('btn-record'),
  btnRecordLabel: document.getElementById('btn-record-label'),
  fileUpload: document.getElementById('file-upload'),
  btnPreviewRef: document.getElementById('btn-preview-ref'),
  saveBar: document.getElementById('save-bar'),
  voiceNameInput: document.getElementById('voice-name-input'),
  btnSaveVoice: document.getElementById('btn-save-voice'),
  voicesCount: document.getElementById('voices-count'),
  voiceList: document.getElementById('voice-list'),

  activeVoiceChip: document.getElementById('active-voice-chip'),
  activeVoiceName: document.getElementById('active-voice-name'),
  ttsInput: document.getElementById('tts-input'),
  charCount: document.getElementById('char-count'),
  chunkCount: document.getElementById('chunk-count'),
  sliderExag: document.getElementById('slider-exag'),
  valExag: document.getElementById('val-exag'),
  clarityCard: document.getElementById('clarity-card'),
  sliderClarity: document.getElementById('slider-clarity'),
  valClarity: document.getElementById('val-clarity'),
  sliderSpeed: document.getElementById('slider-speed'),
  valSpeed: document.getElementById('val-speed'),
  sliderPitch: document.getElementById('slider-pitch'),
  valPitch: document.getElementById('val-pitch'),
  btnGenerate: document.getElementById('btn-generate'),
  genStatus: document.getElementById('gen-status'),

  outputDeck: document.getElementById('output-deck'),
  outDuration: document.getElementById('out-duration'),
  outputWave: document.getElementById('output-wave'),
  btnPlayOut: document.getElementById('btn-play-out'),
  btnDownloadWav: document.getElementById('btn-download-wav'),
  historySection: document.getElementById('history-section'),
  historyList: document.getElementById('history-list'),
  btnClearHistory: document.getElementById('btn-clear-history'),
};

const state = {
  scriptIdx: 0,
  selectedTier: 'hd', // 'hd' (100M Studio HD) | 'fast' (18M Fast)
  loadedTier: null,
  engineState: 'idle', // idle | loading | ready | error
  worker: null,
  workerResolvers: new Map(),

  // Recording & multi-take draft builder
  isRecording: false,
  mediaRecorder: null,
  mediaStream: null,
  micAudioCtx: null,
  analyser: null,
  recChunks: [],
  recStartMs: 0,
  recTimerId: null,
  scopeRaf: null,
  draftTakes: [], // [{ pcm: Float32Array, duration: number }]
  draftPCM: null,
  draftDuration: 0,

  // Saved voices
  voices: [],
  activeVoiceId: null,

  // Playback
  playAudio: null,
  currentOutBlob: null,
  currentOutUrl: null,
  currentOutPCM: null,
  history: [],
  isGenerating: false,
};

/* ==========================================================================
   Web Worker Client (Dual-Engine Pocket TTS ONNX)
   ========================================================================== */
function ensureWorker() {
  if (state.worker) return state.worker;
  const w = new Worker(new URL('./tts-worker.js?v=5', import.meta.url), { type: 'module' });
  w.addEventListener('message', (e) => {
    const { type, data } = e.data || {};
    if (type === 'load:status') {
      els.loadLabel.textContent = data.message;
    } else if (type === 'load:progress') {
      els.loadBanner.hidden = false;
      els.loadPercent.textContent = `${data.overallPercent}%`;
      els.loadBar.style.width = `${data.overallPercent}%`;
      els.loadFile.textContent = data.file;
      if (data.compiling) {
        els.loadLabel.textContent = `Initializing ${state.selectedTier === 'hd' ? 'Studio HD 100M' : 'Fast 18M'} neural sessions…`;
      }
    } else if (type === 'load:complete') {
      state.engineState = 'ready';
      state.loadedTier = data.tier;
      els.loadBar.style.width = '100%';
      els.loadPercent.textContent = '100%';
      setTimeout(() => { els.loadBanner.hidden = true; }, 650);
      setEngineUI('ready', `Ready · ${data.tier === 'hd' ? 'HD 100M' : 'Fast 18M'}`);
      els.btnLoadEngine.textContent = 'Loaded';
      els.btnLoadEngine.disabled = true;
      resolveWaiter('load', data);
    } else if (type === 'encode:complete') {
      resolveWaiter(`encode:${data.id}`, data);
    } else if (type === 'generate:chunk') {
      resolveWaiter(`chunk:${data.requestId}:${data.chunkIndex}`, new Float32Array(data.waveform));
    } else if (type === 'error') {
      const msg = data?.message || 'Unknown AI engine error';
      if (state.engineState === 'loading') {
        state.engineState = 'error';
        setEngineUI('error', 'Load failed');
        els.btnLoadEngine.disabled = false;
        els.btnLoadEngine.textContent = 'Retry Load';
        els.loadLabel.textContent = `Error: ${msg}`;
      }
      rejectAllWaiters(new Error(msg));
    }
  });
  state.worker = w;
  return w;
}

function waitFor(key) {
  return new Promise((resolve, reject) => {
    state.workerResolvers.set(key, { resolve, reject });
  });
}

function resolveWaiter(key, value) {
  const w = state.workerResolvers.get(key);
  if (w) {
    state.workerResolvers.delete(key);
    w.resolve(value);
  }
}

function rejectAllWaiters(err) {
  for (const [, w] of state.workerResolvers) w.reject(err);
  state.workerResolvers.clear();
}

function setEngineUI(mode, text) {
  els.enginePill.dataset.state = mode;
  els.engineStatusText.textContent = text;
}

async function loadEngineIfNeeded() {
  if (state.engineState === 'ready' && state.loadedTier === state.selectedTier) return;
  if (state.engineState === 'loading') return waitFor('load');

  state.engineState = 'loading';
  const isHD = state.selectedTier === 'hd';
  setEngineUI('loading', isHD ? 'Loading HD…' : 'Loading 18M…');
  els.btnLoadEngine.disabled = true;
  els.loadBanner.hidden = false;
  els.loadPercent.textContent = '0%';
  els.loadBar.style.width = '2%';
  els.loadFile.textContent = `Connecting to ${isHD ? 'Studio HD 100M (~159 MB)' : 'Fast 18M (~71 MB)'}…`;

  const w = ensureWorker();
  const p = waitFor('load');
  w.postMessage({ type: 'load', data: { tier: state.selectedTier } });
  return p;
}

function selectTier(tier) {
  if (state.isGenerating || state.engineState === 'loading') return;
  state.selectedTier = tier;
  els.tierBtns.forEach((b) => b.classList.toggle('is-active', b.dataset.tier === tier));
  els.clarityCard.classList.toggle('is-dim', tier !== 'hd');
  els.sliderClarity.disabled = tier !== 'hd';

  if (state.loadedTier === tier) {
    setEngineUI('ready', `Ready · ${tier === 'hd' ? 'HD 100M' : 'Fast 18M'}`);
    els.btnLoadEngine.textContent = 'Loaded';
    els.btnLoadEngine.disabled = true;
  } else {
    state.engineState = 'idle';
    setEngineUI('idle', tier === 'hd' ? 'HD Idle' : 'Fast Idle');
    els.btnLoadEngine.textContent = 'Load AI';
    els.btnLoadEngine.disabled = false;
  }
}

/* ==========================================================================
   Oscilloscope & Waveform Drawing
   ========================================================================== */
function drawIdleScope() {
  const cv = els.boothScope;
  const rect = cv.getBoundingClientRect();
  cv.width = Math.max(240, Math.round(rect.width * devicePixelRatio));
  cv.height = Math.max(80, Math.round(rect.height * devicePixelRatio));
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.strokeStyle = 'rgba(56, 232, 255, 0.22)';
  ctx.lineWidth = 1.5 * devicePixelRatio;
  ctx.beginPath();
  ctx.moveTo(0, cv.height * 0.5);
  ctx.lineTo(cv.width, cv.height * 0.5);
  ctx.stroke();
}

function drawStaticWaveform(canvas, pcm, color = '#38e8ff') {
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(240, Math.round(rect.width * devicePixelRatio));
  canvas.height = Math.max(60, Math.round(rect.height * devicePixelRatio));
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!pcm || !pcm.length) {
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1 * devicePixelRatio;
    ctx.beginPath();
    ctx.moveTo(0, H * 0.5);
    ctx.lineTo(W, H * 0.5);
    ctx.stroke();
    return;
  }

  const bars = Math.min(120, Math.max(48, Math.floor(W / (4 * devicePixelRatio))));
  const step = Math.max(1, Math.floor(pcm.length / bars));
  const barW = W / bars;
  ctx.fillStyle = color;

  for (let i = 0; i < bars; i++) {
    let peak = 0;
    const start = i * step;
    const end = Math.min(pcm.length, start + step);
    for (let j = start; j < end; j++) {
      const a = Math.abs(pcm[j]);
      if (a > peak) peak = a;
    }
    const bh = Math.max(2 * devicePixelRatio, peak * H * 0.86);
    const x = i * barW + barW * 0.2;
    ctx.fillRect(x, (H - bh) * 0.5, Math.max(1.5, barW * 0.6), bh);
  }
}

function startLiveScope() {
  const cv = els.boothScope;
  const rect = cv.getBoundingClientRect();
  cv.width = Math.max(240, Math.round(rect.width * devicePixelRatio));
  cv.height = Math.max(80, Math.round(rect.height * devicePixelRatio));
  const ctx = cv.getContext('2d');
  const buf = new Uint8Array(state.analyser.fftSize);

  const loop = () => {
    if (!state.isRecording || !state.analyser) return;
    state.analyser.getByteTimeDomainData(buf);

    let sumSq = 0;
    const W = cv.width;
    const H = cv.height;
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = '#ff4d6a';
    ctx.lineWidth = 2.2 * devicePixelRatio;
    ctx.beginPath();

    for (let i = 0; i < buf.length; i++) {
      const v = (buf[i] - 128) / 128;
      sumSq += v * v;
      const x = (i / (buf.length - 1)) * W;
      const y = H * 0.5 + v * H * 0.42;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const rms = Math.sqrt(sumSq / buf.length);
    els.vuFill.style.width = `${Math.min(100, Math.round(rms * 320))}%`;
    state.scopeRaf = requestAnimationFrame(loop);
  };
  state.scopeRaf = requestAnimationFrame(loop);
}

/* ==========================================================================
   Multi-Take Microphone Recording & Upload (Up to 36–45s!)
   ========================================================================== */
function rebuildDraftFromTakes() {
  if (!state.draftTakes.length) {
    state.draftPCM = null;
    state.draftDuration = 0;
    els.takesBar.hidden = true;
    els.saveBar.hidden = true;
    els.btnPreviewRef.disabled = true;
    els.btnRecordLabel.textContent = 'Record Take';
    els.micTimer.textContent = '00:00';
    els.scopeHint.textContent = 'Record 1–3 takes (15–36s total) for best accuracy';
    drawIdleScope();
    updateActiveVoiceChip();
    return;
  }

  const merged = concatPCMWithPauses(
    state.draftTakes.map((t) => t.pcm),
    0.18,
    MAX_REF_SECONDS
  );
  state.draftPCM = merged;
  state.draftDuration = merged.length / SAMPLE_RATE;

  els.takesBar.hidden = false;
  els.takesChips.innerHTML = '';
  state.draftTakes.forEach((tk, i) => {
    const sp = document.createElement('span');
    sp.className = 'take-pill';
    sp.textContent = `Take ${i + 1} · ${tk.duration.toFixed(1)}s`;
    els.takesChips.appendChild(sp);
  });

  els.micTimer.textContent = formatTime(state.draftDuration);
  els.scopeHint.textContent = `${state.draftTakes.length} ${state.draftTakes.length === 1 ? 'take' : 'takes'} · ${state.draftDuration.toFixed(1)}s clean audio ready`;
  drawStaticWaveform(els.boothScope, merged, '#38e8ff');
  els.btnPreviewRef.disabled = false;
  els.saveBar.hidden = false;
  els.btnRecordLabel.textContent = state.draftDuration < 34 ? '+ Add Take' : 'Record Take';

  // Evict live draft cache in worker so newly added takes re-encode cleanly!
  if (state.worker) state.worker.postMessage({ type: 'evict_speaker', data: { id: 'draft-live' } });
  updateActiveVoiceChip();
}

async function toggleRecording() {
  if (state.isRecording) {
    stopRecording();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    state.mediaStream = stream;
    state.recChunks = [];

    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 1024;
    src.connect(analyser);
    state.micAudioCtx = audioCtx;
    state.analyser = analyser;

    const recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) state.recChunks.push(ev.data);
    };
    recorder.onstop = async () => {
      const blob = new Blob(state.recChunks, { type: recorder.mimeType || 'audio/webm' });
      await ingestVoiceClip(blob, 'My Voice');
    };
    state.mediaRecorder = recorder;
    state.isRecording = true;
    state.recStartMs = Date.now();
    recorder.start();

    els.scopeBox.classList.add('is-recording');
    els.recBadge.hidden = false;
    els.scopeHint.textContent = 'Reading clearly… click Stop when done (up to 45s)';
    els.btnRecord.classList.add('is-recording');
    els.btnRecordLabel.textContent = 'Stop Recording';

    state.recTimerId = setInterval(() => {
      const elapsed = (Date.now() - state.recStartMs) / 1000;
      els.micTimer.textContent = formatTime(elapsed);
      if (elapsed >= MAX_REF_SECONDS) stopRecording();
    }, 120);

    startLiveScope();
  } catch (err) {
    els.scopeHint.textContent = `Mic access denied: ${err.message}`;
  }
}

function stopRecording() {
  if (!state.isRecording) return;
  state.isRecording = false;
  clearInterval(state.recTimerId);
  cancelAnimationFrame(state.scopeRaf);
  els.vuFill.style.width = '0%';
  els.scopeBox.classList.remove('is-recording');
  els.recBadge.hidden = true;
  els.btnRecord.classList.remove('is-recording');
  els.btnRecordLabel.textContent = 'Record Take';

  if (state.mediaRecorder && state.mediaRecorder.state !== 'inactive') {
    state.mediaRecorder.stop();
  }
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((t) => t.stop());
    state.mediaStream = null;
  }
  if (state.micAudioCtx) {
    state.micAudioCtx.close().catch(() => {});
    state.micAudioCtx = null;
    state.analyser = null;
  }
}

async function ingestVoiceClip(blob, suggestedName = 'My Voice') {
  const studioClean = !!els.chkStudioClean.checked;
  els.scopeHint.textContent = studioClean
    ? 'Applying studio noise gate & 24 kHz leveling…'
    : 'Processing 24 kHz voice print…';

  try {
    const { pcm, duration } = await decodeTo24kMono(blob, { studioClean });
    if (duration < 1.5) {
      els.scopeHint.textContent = 'Clip too short — record at least 4–15 seconds.';
      return;
    }
    state.draftTakes.push({ pcm, duration });
    if (!els.voiceNameInput.value.trim()) {
      els.voiceNameInput.value = suggestedName;
    }
    rebuildDraftFromTakes();
    // Auto-advance guided script so adding Take 2 / Take 3 naturally gives you Numbers & Expressive scripts!
    state.scriptIdx = (state.scriptIdx + 1) % GUIDED_SCRIPTS.length;
    renderScript();
  } catch (err) {
    els.scopeHint.textContent = `Could not decode audio: ${err.message}`;
  }
}

/* ==========================================================================
   Saved Voices Management (IndexedDB)
   ========================================================================== */
async function refreshVoices() {
  state.voices = await listVoices();
  els.voicesCount.textContent = `${state.voices.length} saved`;
  renderVoiceList();

  if (!state.activeVoiceId && state.voices.length) {
    selectVoice(state.voices[0].id);
  } else if (state.activeVoiceId && !state.voices.some((v) => v.id === state.activeVoiceId)) {
    state.activeVoiceId = state.voices[0]?.id || null;
    updateActiveVoiceChip();
  }
}

function selectVoice(id) {
  state.activeVoiceId = id;
  renderVoiceList();
  updateActiveVoiceChip();
}

function updateActiveVoiceChip() {
  const active = state.voices.find((v) => v.id === state.activeVoiceId);
  if (active) {
    els.activeVoiceChip.dataset.ready = 'true';
    els.activeVoiceName.textContent = `${active.name} (${active.duration.toFixed(1)}s)`;
  } else if (state.draftPCM) {
    els.activeVoiceChip.dataset.ready = 'true';
    els.activeVoiceName.textContent = `Live Draft (${state.draftDuration.toFixed(1)}s)`;
  } else {
    els.activeVoiceChip.dataset.ready = 'false';
    els.activeVoiceName.textContent = 'No voice selected';
  }
}

function renderVoiceList() {
  els.voiceList.innerHTML = '';
  if (!state.voices.length) {
    const li = document.createElement('li');
    li.className = 'empty-note';
    li.textContent = 'Record 1–3 takes (or upload a 15–36s clip) to build a high-accuracy voice profile.';
    els.voiceList.appendChild(li);
    return;
  }

  for (const v of state.voices) {
    const li = document.createElement('li');
    li.className = 'voice-item' + (v.id === state.activeVoiceId ? ' is-active' : '');
    const takesTxt = v.takes > 1 ? ` · ${v.takes} takes` : '';
    li.innerHTML = `
      <div class="voice-item-info">
        <span class="voice-item-name"></span>
        <span class="voice-item-meta">${v.duration.toFixed(1)}s${takesTxt} · 24 kHz</span>
      </div>
      <div class="voice-item-btns">
        <button type="button" class="icon-btn" data-act="play" title="Play sample">▶</button>
        <button type="button" class="icon-btn danger" data-act="del" title="Delete voice">✕</button>
      </div>
    `;
    li.querySelector('.voice-item-name').textContent = v.name;
    li.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-act]');
      if (!btn) {
        selectVoice(v.id);
        drawStaticWaveform(els.boothScope, new Float32Array(v.pcm), '#38e8ff');
        return;
      }
      e.stopPropagation();
      if (btn.dataset.act === 'play') {
        playPCM(new Float32Array(v.pcm), btn, '■');
      } else if (btn.dataset.act === 'del') {
        deleteVoice(v.id).then(() => {
          if (state.worker) state.worker.postMessage({ type: 'evict_speaker', data: { id: v.id } });
          refreshVoices();
        });
      }
    });
    els.voiceList.appendChild(li);
  }
}

async function handleSaveVoice() {
  if (!state.draftPCM) return;
  const name = els.voiceNameInput.value.trim() || `Voice ${state.voices.length + 1}`;
  const profile = {
    id: `voice-${Date.now()}`,
    name,
    createdAt: Date.now(),
    duration: state.draftDuration,
    takes: state.draftTakes.length || 1,
    pcm: state.draftPCM,
  };
  await saveVoice(profile);
  els.voiceNameInput.value = '';
  state.draftTakes = [];
  rebuildDraftFromTakes();
  await refreshVoices();
  selectVoice(profile.id);
}

/* ==========================================================================
   Neural Speech Generation Pipeline
   ========================================================================== */
function stopPCM() {
  if (state.playAudio) {
    try { state.playAudio.pause(); } catch (_) {}
    state.playAudio = null;
  }
  if (state.playUrl) {
    URL.revokeObjectURL(state.playUrl);
    state.playUrl = null;
  }
  if (state.playBtn) {
    state.playBtn.textContent = state.playBtnOrig || '▶';
    state.playBtn = null;
    state.playBtnOrig = null;
  }
}

function playPCM(pcm, triggerBtn = null, stopLabel = '■') {
  if (triggerBtn && state.playBtn === triggerBtn && state.playAudio && !state.playAudio.paused) {
    stopPCM();
    return;
  }
  stopPCM();
  const wav = encodeWAV(pcm, SAMPLE_RATE);
  const url = URL.createObjectURL(wav);
  const audio = new Audio(url);
  state.playAudio = audio;
  state.playUrl = url;
  if (triggerBtn) {
    state.playBtn = triggerBtn;
    state.playBtnOrig = triggerBtn.textContent;
    triggerBtn.textContent = stopLabel;
  }
  audio.onended = stopPCM;
  audio.onerror = stopPCM;
  audio.play().catch(stopPCM);
}

async function handleGenerate() {
  if (state.isGenerating) return;
  const text = els.ttsInput.value.trim();
  if (!text) {
    els.genStatus.textContent = 'Type something to speak first.';
    return;
  }

  const activeVoice = state.voices.find((v) => v.id === state.activeVoiceId);
  const sourcePCM = activeVoice ? new Float32Array(activeVoice.pcm) : state.draftPCM;
  const speakerId = activeVoice ? activeVoice.id : 'draft-live';

  if (!sourcePCM) {
    els.genStatus.textContent = 'Record or upload a voice sample on the left first!';
    return;
  }

  state.isGenerating = true;
  els.btnGenerate.disabled = true;
  els.genStatus.textContent = 'Preparing neural engine…';

  try {
    await loadEngineIfNeeded();
    const w = ensureWorker();

    els.genStatus.textContent = 'Encoding your voice signature…';
    const pcmCopy = sourcePCM.buffer.slice(sourcePCM.byteOffset, sourcePCM.byteOffset + sourcePCM.byteLength);
    const encPromise = waitFor(`encode:${speakerId}`);
    w.postMessage({ type: 'encode_speaker', data: { id: speakerId, audioBuffer: pcmCopy } }, [pcmCopy]);
    await encPromise;

    const chunks = chunkText(text, 190);
    const exag = parseFloat(els.sliderExag.value);
    const lsdSteps = parseInt(els.sliderClarity.value, 10) || 4;
    const speed = parseFloat(els.sliderSpeed.value);
    const pitchSemitones = parseFloat(els.sliderPitch.value);
    const requestId = `req-${Date.now()}`;
    const generatedChunks = [];

    for (let i = 0; i < chunks.length; i++) {
      els.genStatus.textContent = `Synthesizing chunk ${i + 1} / ${chunks.length}…`;
      const chunkPromise = waitFor(`chunk:${requestId}:${i}`);
      w.postMessage({
        type: 'generate_chunk',
        data: {
          requestId,
          chunkIndex: i,
          totalChunks: chunks.length,
          text: chunks[i],
          speakerId,
          exaggeration: exag,
          lsdSteps,
        },
      });
      const rawWave = await chunkPromise;
      generatedChunks.push(rawWave);
    }

    els.genStatus.textContent = 'Mastering 24 kHz output…';
    const stitched = concatPCMWithPauses(generatedChunks, 0.16);
    const mastered = await processSpeechPCM(stitched, { speed, pitchSemitones });
    const wavBlob = encodeWAV(mastered, SAMPLE_RATE);

    if (state.currentOutUrl) URL.revokeObjectURL(state.currentOutUrl);
    state.currentOutBlob = wavBlob;
    state.currentOutUrl = URL.createObjectURL(wavBlob);
    state.currentOutPCM = mastered;

    const dur = mastered.length / SAMPLE_RATE;
    els.outputDeck.dataset.empty = 'false';
    els.outDuration.textContent = formatTime(dur);
    drawStaticWaveform(els.outputWave, mastered, '#38e8ff');
    els.btnPlayOut.disabled = false;
    els.btnDownloadWav.disabled = false;
    els.genStatus.textContent = `Done (${dur.toFixed(1)}s)`;

    playCurrentOutput();

    state.history.unshift({
      text,
      voiceName: activeVoice ? activeVoice.name : 'Live Draft',
      duration: dur,
      blob: wavBlob,
    });
    if (state.history.length > 8) state.history.pop();
    renderHistory();
  } catch (err) {
    els.genStatus.textContent = `Error: ${err.message}`;
  } finally {
    state.isGenerating = false;
    els.btnGenerate.disabled = false;
  }
}

function playCurrentOutput() {
  if (!state.currentOutUrl) return;
  if (state.playAudio) {
    state.playAudio.pause();
    state.playAudio = null;
  }
  const audio = new Audio(state.currentOutUrl);
  els.btnPlayOut.textContent = '⏸ Pause';
  audio.onended = () => {
    els.btnPlayOut.textContent = '▶ Play';
    state.playAudio = null;
  };
  state.playAudio = audio;
  audio.play().catch(() => {
    els.btnPlayOut.textContent = '▶ Play';
  });
}

function downloadWAVBlob(blob, label = 'mimic-speech') {
  const safe = label.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 24) || 'mimic';
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${safe}-${Date.now()}.wav`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderHistory() {
  els.historySection.hidden = state.history.length === 0;
  els.historyList.innerHTML = '';
  for (const item of state.history) {
    const li = document.createElement('li');
    li.className = 'history-item';
    li.innerHTML = `
      <span class="history-text"></span>
      <span class="mono muted">${item.duration.toFixed(1)}s</span>
      <button type="button" class="icon-btn" data-act="play" title="Play">▶</button>
      <button type="button" class="icon-btn" data-act="dl" title="Download WAV">↓</button>
    `;
    li.querySelector('.history-text').textContent = `[${item.voiceName}] ${item.text}`;
    li.querySelector('[data-act="play"]').addEventListener('click', () => {
      const u = URL.createObjectURL(item.blob);
      const a = new Audio(u);
      a.onended = () => URL.revokeObjectURL(u);
      a.play().catch(() => {});
    });
    li.querySelector('[data-act="dl"]').addEventListener('click', () => {
      downloadWAVBlob(item.blob, item.voiceName);
    });
    els.historyList.appendChild(li);
  }
}

function renderScript() {
  const sc = GUIDED_SCRIPTS[state.scriptIdx];
  els.scriptLabel.textContent = sc.label;
  els.scriptText.textContent = sc.text;
}

function updateTextStats() {
  const txt = els.ttsInput.value.trim();
  const chunks = chunkText(txt, 190);
  els.charCount.textContent = `${txt.length} chars`;
  els.chunkCount.textContent = `${chunks.length} ${chunks.length === 1 ? 'chunk' : 'chunks'}`;
}

function init() {
  renderScript();
  drawIdleScope();
  drawStaticWaveform(els.outputWave, null);
  updateTextStats();
  refreshVoices();

  els.tierBtns.forEach((btn) => {
    btn.addEventListener('click', () => selectTier(btn.dataset.tier));
  });

  els.btnNextScript.addEventListener('click', () => {
    state.scriptIdx = (state.scriptIdx + 1) % GUIDED_SCRIPTS.length;
    renderScript();
  });

  els.btnLoadEngine.addEventListener('click', () => {
    loadEngineIfNeeded().catch(() => {});
  });

  els.btnRecord.addEventListener('click', toggleRecording);

  els.fileUpload.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const baseName = file.name.replace(/\.[^.]+$/, '').slice(0, 24) || 'Uploaded Voice';
    await ingestVoiceClip(file, baseName);
    e.target.value = '';
  });

  els.btnClearTakes.addEventListener('click', () => {
    state.draftTakes = [];
    rebuildDraftFromTakes();
  });

  els.btnPreviewRef.addEventListener('click', () => {
    if (state.draftPCM) playPCM(state.draftPCM, els.btnPreviewRef, '■ Stop');
  });

  els.btnSaveVoice.addEventListener('click', handleSaveVoice);
  els.voiceNameInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') handleSaveVoice();
  });

  document.querySelectorAll('.chip[data-sample]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const sample = SAMPLE_PROMPTS[btn.dataset.sample];
      if (sample) {
        els.ttsInput.value = sample;
        updateTextStats();
      }
    });
  });

  els.ttsInput.addEventListener('input', updateTextStats);

  els.sliderExag.addEventListener('input', () => {
    els.valExag.textContent = parseFloat(els.sliderExag.value).toFixed(2);
  });
  els.sliderClarity.addEventListener('input', () => {
    els.valClarity.textContent = els.sliderClarity.value;
  });
  els.sliderSpeed.addEventListener('input', () => {
    els.valSpeed.textContent = `${parseFloat(els.sliderSpeed.value).toFixed(2)}×`;
  });
  els.sliderPitch.addEventListener('input', () => {
    const v = parseFloat(els.sliderPitch.value);
    els.valPitch.textContent = `${v > 0 ? '+' : ''}${v} st`;
  });

  els.btnGenerate.addEventListener('click', handleGenerate);

  els.btnPlayOut.addEventListener('click', () => {
    if (state.playAudio && !state.playAudio.paused) {
      state.playAudio.pause();
      els.btnPlayOut.textContent = '▶ Play';
    } else {
      playCurrentOutput();
    }
  });

  els.btnDownloadWav.addEventListener('click', () => {
    if (state.currentOutBlob) {
      const active = state.voices.find((v) => v.id === state.activeVoiceId);
      downloadWAVBlob(state.currentOutBlob, active?.name || 'mimic');
    }
  });

  els.btnClearHistory.addEventListener('click', () => {
    state.history = [];
    renderHistory();
  });

  window.addEventListener('resize', () => {
    if (!state.isRecording) {
      if (state.draftPCM) drawStaticWaveform(els.boothScope, state.draftPCM, '#38e8ff');
      else drawIdleScope();
    }
    if (state.currentOutPCM) drawStaticWaveform(els.outputWave, state.currentOutPCM, '#38e8ff');
  });
}

init();
