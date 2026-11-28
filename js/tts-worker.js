/* ==========================================================================
   tts-worker.js — Dual-Engine Kyutai Pocket TTS ONNX Voice Cloning Worker
   Supports TWO on-device neural models:
     1. Studio HD (100M, ~159 MB, 1024-dim speaker conditioning, multi-step LSD flow)
        Repo: KevinAHM/pocket-tts-onnx (onnx/english_2026-04)
     2. Fast (18M, ~71 MB, 512-dim speaker conditioning, 1-step drifting flow)
        Repo: maxime/pocket-tts-18m-onnx (english_18m_refl_2026-10)
   Supports up to 36 seconds of clean multi-take voice conditioning!
   ========================================================================== */

import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.min.mjs';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';
ort.env.wasm.numThreads = 1;

const CACHE_NAME = 'mimic-pocket-tts-v2';

const MODELS = {
  hd: {
    label: 'Studio HD (100M)',
    baseUrl: 'https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04',
    kind: 'hd100',
    maxVoiceSec: 30,
    files: [
      { key: 'bundle', name: 'bundle.json', bytes: 25000 },
      { key: 'bos', name: 'bos_before_voice.npy', bytes: 4200 },
      { key: 'tokenizer', name: 'tokenizer.model', bytes: 60000 },
      { key: 'flow', name: 'flow_lm_flow_int8.onnx', bytes: 10500000 },
      { key: 'text', name: 'text_conditioner_int8.onnx', bytes: 16800000 },
      { key: 'decoder', name: 'mimi_decoder_int8.onnx', bytes: 23000000 },
      { key: 'encoder', name: 'mimi_encoder.onnx', bytes: 39800000 },
      { key: 'main', name: 'flow_lm_main_int8.onnx', bytes: 76500000 },
    ],
  },
  fast: {
    label: 'Fast (18M)',
    baseUrl: 'https://huggingface.co/maxime/pocket-tts-18m-onnx/resolve/main/english_18m_refl_2026-10',
    kind: 'fast18',
    maxVoiceSec: 28,
    files: [
      { key: 'bundle', name: 'bundle.json', bytes: 25000 },
      { key: 'bos', name: 'bos_before_voice.npy', bytes: 4200 },
      { key: 'tokenizer', name: 'tokenizer.model', bytes: 60000 },
      { key: 'flow', name: 'flow_lm_flow.onnx', bytes: 3200000 },
      { key: 'text', name: 'text_conditioner.onnx', bytes: 8400000 },
      { key: 'decoder', name: 'mimi_decoder.onnx', bytes: 10500000 },
      { key: 'main', name: 'flow_lm_main_int8.onnx', bytes: 13600000 },
      { key: 'encoder', name: 'mimi_encoder.onnx', bytes: 38800000 },
    ],
  },
};

let activeTier = null; // 'hd' | 'fast'
let bundle = null;
let bosBeforeVoice = null;
let tokenizer = null;
let sessions = null;
const speakerCache = new Map(); // `${tier}:${id}` -> { data, frames, dim }

/* ==========================================================================
   Cached Fetch with Real Byte Progress
   ========================================================================== */
async function fetchCachedWithProgress(url, onBytes) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onBytes(buf.byteLength, buf.byteLength);
      return buf;
    }
  } catch (_) {}

  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url.split('/').pop()}`);

  const total = Number(resp.headers.get('content-length') || 0);
  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    onBytes(buf.byteLength, total || buf.byteLength);
    try { if (cache) await cache.put(url, new Response(buf.slice(0))); } catch (_) {}
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onBytes(loaded, total || loaded);
  }

  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  const buf = merged.buffer;
  try { if (cache) await cache.put(url, new Response(buf.slice(0))); } catch (_) {}
  return buf;
}

function parseNpyFloat32(buf) {
  const view = new DataView(buf);
  const major = view.getUint8(6);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const dataOffset = (major === 1 ? 10 : 12) + headerLen;
  return new Float32Array(buf.slice(dataOffset));
}

function parseSentencePieceModel(buf) {
  const bytes = new Uint8Array(buf);
  const dec = new TextDecoder('utf-8');
  let pos = 0;

  function readVarint() {
    let res = 0;
    let shift = 0;
    while (pos < bytes.length) {
      const b = bytes[pos++];
      res += (b & 0x7f) * Math.pow(2, shift);
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    return res;
  }

  const pieces = [];
  let unkId = 0;

  while (pos < bytes.length) {
    const tag = readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 1 && wire === 2) {
      const len = readVarint();
      const end = pos + len;
      let piece = '';
      let score = -10.0;
      let type = 1;
      while (pos < end) {
        const pt = readVarint();
        const pf = pt >>> 3;
        const pw = pt & 7;
        if (pf === 1 && pw === 2) {
          const slen = readVarint();
          piece = dec.decode(bytes.subarray(pos, pos + slen));
          pos += slen;
        } else if (pf === 2 && pw === 5) {
          const dv = new DataView(bytes.buffer, bytes.byteOffset + pos, 4);
          score = dv.getFloat32(0, true);
          pos += 4;
        } else if (pf === 3 && pw === 0) {
          type = readVarint();
        } else if (pw === 0) {
          readVarint();
        } else if (pw === 2) {
          pos += readVarint();
        } else if (pw === 5) {
          pos += 4;
        } else if (pw === 1) {
          pos += 8;
        }
      }
      const id = pieces.length;
      if (type === 2) unkId = id;
      pieces.push({ id, piece, score, type });
    } else if (wire === 0) {
      readVarint();
    } else if (wire === 2) {
      pos += readVarint();
    } else if (wire === 5) {
      pos += 4;
    } else if (wire === 1) {
      pos += 8;
    }
  }

  const map = new Map();
  let maxLen = 1;
  for (const p of pieces) {
    if (p.type === 1 || p.type === 4) {
      map.set(p.piece, p);
      if (p.piece.length > maxLen) maxLen = p.piece.length;
    }
  }

  return {
    encode(rawText) {
      const normalized = '\u2581' + rawText.trim().replace(/\s+/g, '\u2581');
      const n = normalized.length;
      const best = new Float64Array(n + 1).fill(-Infinity);
      const back = new Int32Array(n + 1).fill(-1);
      const tok = new Int32Array(n + 1).fill(unkId);
      best[0] = 0;

      for (let i = 0; i < n; i++) {
        if (best[i] === -Infinity) continue;
        let matched = false;
        const limit = Math.min(n, i + maxLen);
        for (let j = i + 1; j <= limit; j++) {
          const sub = normalized.slice(i, j);
          const entry = map.get(sub);
          if (entry) {
            matched = true;
            const sc = best[i] + entry.score;
            if (sc > best[j]) {
              best[j] = sc;
              back[j] = i;
              tok[j] = entry.id;
            }
          }
        }
        if (!matched) {
          const sc = best[i] - 100.0;
          if (sc > best[i + 1]) {
            best[i + 1] = sc;
            back[i + 1] = i;
            tok[i + 1] = unkId;
          }
        }
      }

      const ids = [];
      let cur = n;
      while (cur > 0 && back[cur] >= 0) {
        ids.push(tok[cur]);
        cur = back[cur];
      }
      ids.reverse();
      return ids;
    },
  };
}

/* ==========================================================================
   Engine Loader (Supports switching cleanly between Studio HD 100M & Fast 18M)
   ========================================================================== */
async function loadEngine(requestedTier = 'hd') {
  const tier = MODELS[requestedTier] ? requestedTier : 'hd';
  if (activeTier === tier && sessions) {
    self.postMessage({ type: 'load:complete', data: { tier, label: MODELS[tier].label } });
    return;
  }

  // Release previous sessions cleanly if switching tiers
  if (sessions) {
    for (const s of Object.values(sessions)) {
      try { await s.release(); } catch (_) {}
    }
    sessions = null;
    activeTier = null;
  }

  const cfg = MODELS[tier];
  const expectedTotal = cfg.files.reduce((s, f) => s + f.bytes, 0);
  const totMb = Math.round(expectedTotal / 1048576);

  self.postMessage({
    type: 'load:status',
    data: { message: `Downloading ${cfg.label} (~${totMb} MB, cached locally)…`, tier },
  });

  const progressMap = new Map(cfg.files.map((f) => [f.key, 0]));
  let lastEmit = 0;

  const emitProgress = (label, force = false) => {
    const now = performance.now();
    if (!force && now - lastEmit < 100) return;
    lastEmit = now;
    let sum = 0;
    for (const v of progressMap.values()) sum += v;
    const pct = Math.min(98, Math.round((sum / expectedTotal) * 100));
    const mb = (sum / 1048576).toFixed(0);
    self.postMessage({
      type: 'load:progress',
      data: {
        file: `${label} · ${mb} / ${totMb} MB`,
        overallPercent: pct,
        compiling: false,
      },
    });
  };

  const fetched = {};
  await Promise.all(
    cfg.files.map(async (f) => {
      const url = `${cfg.baseUrl}/${f.name}`;
      fetched[f.key] = await fetchCachedWithProgress(url, (loaded) => {
        progressMap.set(f.key, Math.min(loaded, f.bytes));
        emitProgress(f.name);
      });
      progressMap.set(f.key, f.bytes);
      emitProgress(f.name, true);
    })
  );

  self.postMessage({
    type: 'load:progress',
    data: {
      file: `Initializing ${cfg.label} neural sessions…`,
      overallPercent: 99,
      compiling: true,
    },
  });

  bundle = JSON.parse(new TextDecoder().decode(fetched.bundle));
  bosBeforeVoice = parseNpyFloat32(fetched.bos);
  tokenizer = parseSentencePieceModel(fetched.tokenizer);

  const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const [text, flow, decoder, main, encoder] = await Promise.all([
    ort.InferenceSession.create(fetched.text, opts),
    ort.InferenceSession.create(fetched.flow, opts),
    ort.InferenceSession.create(fetched.decoder, opts),
    ort.InferenceSession.create(fetched.main, opts),
    ort.InferenceSession.create(fetched.encoder, opts),
  ]);

  sessions = { text, flow, decoder, main, encoder };
  activeTier = tier;

  self.postMessage({
    type: 'load:complete',
    data: { tier, label: cfg.label },
  });
}

/* ==========================================================================
   Voice Encoding (Up to 36s of Multi-Take Clean 24kHz Speech!)
   ========================================================================== */
async function encodeSpeaker({ id, audioBuffer }) {
  if (!sessions || !activeTier) throw new Error('Neural engine not loaded');
  const cacheKey = `${activeTier}:${id}`;
  if (speakerCache.has(cacheKey)) {
    self.postMessage({ type: 'encode:complete', data: { id, cached: true } });
    return;
  }

  const cfg = MODELS[activeTier];
  const raw = new Float32Array(audioBuffer);
  const maxSamples = Math.min(raw.length, 24000 * cfg.maxVoiceSec);
  const frameSize = bundle.frame_size || bundle.samples_per_frame || 1920;

  // Encode in safe 8-second chunks (100 frames) to prevent 32-bit WASM OOM
  // and quadratic O(T^2) attention slowdowns on 15-30s voice clips!
  const chunkSamples = 24000 * 8; // exact multiple of 1920 (100 frames)
  const inName = sessions.encoder.inputNames[0];
  const outName = sessions.encoder.outputNames[0];

  const pieces = [];
  let totalTv = 0;
  let dim = 0;

  for (let offset = 0; offset < maxSamples; offset += chunkSamples) {
    const end = Math.min(maxSamples, offset + chunkSamples);
    const sliceLen = end - offset;
    // Skip tiny trailing slivers (< 0.4s) if we already have at least one chunk
    if (pieces.length > 0 && sliceLen < 24000 * 0.4) break;

    const paddedLen = Math.max(frameSize, Math.ceil(sliceLen / frameSize) * frameSize);
    const chunkAudio = new Float32Array(paddedLen);
    chunkAudio.set(raw.subarray(offset, end), 0);

    const out = await sessions.encoder.run({
      [inName]: new ort.Tensor('float32', chunkAudio, [1, 1, paddedLen]),
    });
    const cond = out[outName]; // [1, T_i, dim]
    const ti = cond.dims[1];
    dim = cond.dims[2];
    pieces.push(new Float32Array(cond.data));
    totalTv += ti;
    try { cond.dispose?.(); } catch (_) {}
  }

  let combined;
  let totalFrames;
  let writeOff = 0;
  if (bundle.insert_bos_before_voice && bosBeforeVoice) {
    totalFrames = 1 + totalTv;
    combined = new Float32Array(totalFrames * dim);
    combined.set(bosBeforeVoice.subarray(0, dim), 0);
    writeOff = dim;
  } else {
    totalFrames = totalTv;
    combined = new Float32Array(totalFrames * dim);
  }
  for (const p of pieces) {
    combined.set(p, writeOff);
    writeOff += p.length;
  }

  speakerCache.set(cacheKey, { data: combined, frames: totalFrames, dim });
  self.postMessage({ type: 'encode:complete', data: { id, cached: false } });
}

/* ==========================================================================
   State Tensor Helpers (Supports BOTH Fast 18M & Studio HD 100M Manifests!)
   ========================================================================== */
function makeFast18States(stateSpecs, dynamicMap = {}) {
  const feeds = {};
  for (const spec of stateSpecs) {
    const shape = spec.shape.map((d, idx) =>
      d < 0 && spec.dynamic && spec.dynamic[String(idx)] ? dynamicMap[spec.dynamic[String(idx)]] : d
    );
    const size = shape.reduce((a, b) => a * b, 1);
    if (spec.dtype === 'int64') {
      feeds[spec.name] = new ort.Tensor('int64', new BigInt64Array(size), shape);
    } else {
      feeds[spec.name] = new ort.Tensor('float32', new Float32Array(size), shape);
    }
  }
  return feeds;
}

function makeHD100States(manifest) {
  const feeds = {};
  for (const spec of manifest) {
    const shape = spec.shape;
    const size = shape.reduce((a, b) => a * b, 1);
    const fill = spec.fill || 'zeros';
    if (spec.dtype === 'bool') {
      const arr = new Uint8Array(size);
      if (fill === 'ones') arr.fill(1);
      feeds[spec.input_name] = new ort.Tensor('bool', arr, shape);
    } else if (spec.dtype === 'int64') {
      const arr = new BigInt64Array(size);
      if (fill === 'ones') arr.fill(1n);
      feeds[spec.input_name] = new ort.Tensor('int64', arr, shape);
    } else {
      const arr = new Float32Array(size);
      if (fill === 'nan') arr.fill(NaN);
      else if (fill === 'ones') arr.fill(1.0);
      feeds[spec.input_name] = new ort.Tensor('float32', arr, shape);
    }
  }
  return feeds;
}

function randnArray(len, scale) {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i += 2) {
    const u1 = Math.max(1e-7, Math.random());
    const u2 = Math.random();
    const r = Math.sqrt(-2.0 * Math.log(u1)) * scale;
    const th = 2.0 * Math.PI * u2;
    out[i] = r * Math.cos(th);
    if (i + 1 < len) out[i + 1] = r * Math.sin(th);
  }
  return out;
}

/* ==========================================================================
   Speech Generation (Dispatches cleanly to Studio HD 100M or Fast 18M)
   ========================================================================== */
async function generateChunk({ requestId, chunkIndex, totalChunks, text, speakerId, exaggeration = 0.5, lsdSteps = 4 }) {
  if (!sessions || !activeTier) throw new Error('Neural engine not loaded');
  const voice = speakerCache.get(`${activeTier}:${speakerId}`);
  if (!voice) throw new Error('Voice profile not encoded');

  let clean = text.trim();
  if (!/[.!?]$/.test(clean)) clean += '.';
  const wordCount = clean.split(/\s+/).filter(Boolean).length;
  const tokenIds = tokenizer.encode(clean);
  const idArr = BigInt64Array.from(tokenIds.map((x) => BigInt(x)));

  const textIn = sessions.text.inputNames[0];
  const textOutName = sessions.text.outputNames[0];
  const textOut = await sessions.text.run({
    [textIn]: new ort.Tensor('int64', idArr, [1, idArr.length]),
  });
  const textEmb = textOut[textOutName];
  const tt = textEmb.dims[1];
  const dim = voice.dim;
  const latentDim = bundle.latent_dim || bundle.dims?.latent || 32;
  const frameRate = bundle.frame_rate || 12.5;

  const isHD = MODELS[activeTier].kind === 'hd100';
  const maxSeconds = wordCount / 3.0 + 2.2;
  const maxFrames = Math.min(240, Math.max(24, Math.ceil(maxSeconds * frameRate)));

  let states;
  let mainManifest;
  if (isHD) {
    mainManifest = bundle.flow_lm_state_manifest;
    states = makeHD100States(mainManifest);
  } else {
    mainManifest = bundle.graphs.flow_lm_main.states;
    const cacheLen = voice.frames + tt + maxFrames + 16;
    states = makeFast18States(mainManifest, { cache_len: cacheLen });
  }

  const copyMainStates = (res) => {
    const next = {};
    for (const s of mainManifest) {
      if (isHD) next[s.input_name] = res[s.output_name];
      else next[s.name] = res[s.output];
    }
    return next;
  };

  // 1. Prefill YOUR VOICE conditioning into KV cache
  const emptySeq = new ort.Tensor('float32', new Float32Array(0), [1, 0, latentDim]);
  const voiceTensor = new ort.Tensor('float32', voice.data, [1, voice.frames, dim]);
  let res = await sessions.main.run({
    sequence: emptySeq,
    text_embeddings: voiceTensor,
    ...states,
  });
  states = copyMainStates(res);

  // 2. Prefill text embeddings into KV cache
  res = await sessions.main.run({
    sequence: emptySeq,
    text_embeddings: textEmb,
    ...states,
  });
  states = copyMainStates(res);

  // 3. Autoregressive flow-matching latent generation
  const emptyText = new ort.Tensor('float32', new Float32Array(0), [1, 0, dim]);
  let prevLatent = new Float32Array(latentDim);
  prevLatent.fill(NaN);

  // Tighter, more faithful temperature scaling for high voice likeness
  const temp = isHD
    ? Math.max(0.10, Math.min(0.95, 0.25 + exaggeration * 0.55))
    : Math.max(0.08, Math.min(0.75, 0.12 + exaggeration * 0.32));
  const noiseScale = Math.sqrt(temp);

  const eosThresh = isHD ? -4.0 : (bundle.eos?.threshold ?? -1.0);
  const minFrames = isHD ? 6 : (bundle.eos?.min_frames ?? 6);
  const tailFrames = wordCount <= 4 ? 5 : 3;
  const steps = Math.max(1, Math.min(6, Math.round(lsdSteps || 4)));
  const dt = 1.0 / steps;

  const flowOutName = sessions.flow.outputNames[0];
  const latents = [];
  let eosStep = -1;

  for (let step = 0; step < maxFrames; step++) {
    res = await sessions.main.run({
      sequence: new ort.Tensor('float32', prevLatent, [1, 1, latentDim]),
      text_embeddings: emptyText,
      ...states,
    });
    states = copyMainStates(res);

    const eosLogit = res.eos_logit.data[0];
    if (eosStep < 0 && step >= minFrames && eosLogit > eosThresh) {
      eosStep = step;
    }

    let lat;
    if (isHD) {
      // Multi-step LSD flow matching (1..6 refinement steps for crisp Studio HD voice fidelity!)
      let xArr = randnArray(latentDim, noiseScale);
      for (let j = 0; j < steps; j++) {
        const sT = new ort.Tensor('float32', new Float32Array([j * dt]), [1, 1]);
        const tT = new ort.Tensor('float32', new Float32Array([(j + 1) * dt]), [1, 1]);
        const flowOut = await sessions.flow.run({
          c: res.conditioning,
          s: sT,
          t: tT,
          x: new ort.Tensor('float32', xArr, [1, latentDim]),
        });
        const v = flowOut[flowOutName].data;
        const nextX = new Float32Array(latentDim);
        for (let k = 0; k < latentDim; k++) nextX[k] = xArr[k] + v[k] * dt;
        xArr = nextX;
      }
      lat = xArr;
    } else {
      // Fast 18M 1-step drifting head
      const flowOut = await sessions.flow.run({
        c: res.conditioning,
        x: new ort.Tensor('float32', randnArray(latentDim, noiseScale), [1, latentDim]),
      });
      lat = new Float32Array(flowOut[flowOutName].data);
    }

    latents.push(lat);
    prevLatent = lat;
    if (eosStep >= 0 && step >= eosStep + tailFrames) break;
  }

  // 4. Decode latents -> 24 kHz audio via Mimi Decoder
  const nFrames = latents.length;
  const packed = new Float32Array(nFrames * latentDim);
  for (let i = 0; i < nFrames; i++) packed.set(latents[i], i * latentDim);

  const decStates = isHD
    ? makeHD100States(bundle.mimi_state_manifest)
    : makeFast18States(bundle.graphs.mimi_decoder.states);

  const decInName = sessions.decoder.inputNames[0];
  const decOutName = sessions.decoder.outputNames[0];
  const decOut = await sessions.decoder.run({
    [decInName]: new ort.Tensor('float32', packed, [1, nFrames, latentDim]),
    ...decStates,
  });

  const waveData = decOut[decOutName].data;
  const copy = waveData.buffer.slice(waveData.byteOffset, waveData.byteOffset + waveData.byteLength);
  self.postMessage(
    {
      type: 'generate:chunk',
      data: { requestId, chunkIndex, totalChunks, waveform: copy },
    },
    [copy]
  );
}

let workerQueue = Promise.resolve();

function formatWorkerError(err) {
  if (typeof err === 'number' || (typeof err === 'string' && /^\d+$/.test(err.trim()))) {
    return 'Browser WASM memory limit reached — try a shorter voice clip (10–20s) or switch to Fast (18M).';
  }
  const msg = err?.message || String(err);
  if (/^\d+$/.test(msg.trim())) {
    return 'Browser WASM memory limit reached — try a shorter voice clip (10–20s) or switch to Fast (18M).';
  }
  return msg;
}

self.addEventListener('message', (e) => {
  const { type, data } = e.data || {};
  if (type === 'evict_speaker') {
    if (data?.id) {
      speakerCache.delete(`hd:${data.id}`);
      speakerCache.delete(`fast:${data.id}`);
    }
    return;
  }

  workerQueue = workerQueue.then(async () => {
    try {
      switch (type) {
        case 'load':
          await loadEngine(data?.tier || 'hd');
          break;
        case 'encode_speaker':
          await encodeSpeaker(data);
          break;
        case 'generate_chunk':
          await generateChunk(data);
          break;
        default:
          self.postMessage({ type: 'error', data: { message: `Unknown worker message: ${type}` } });
      }
    } catch (err) {
      self.postMessage({
        type: 'error',
        data: { message: formatWorkerError(err), requestId: data?.requestId },
      });
    }
  });
});
