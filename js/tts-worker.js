/* ==========================================================================
   tts-worker.js — Kyutai Pocket TTS 18M ONNX Neural Voice Cloning Worker
   Model: maxime/pocket-tts-18m-onnx (english_18m_refl_2026-10)
   Total size: ~71 MB across 5 compact ONNX graphs — loads in seconds,
   caches permanently in browser Cache API, and runs 100% locally in WASM/WebGPU!
   ========================================================================== */

import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.min.mjs';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';
ort.env.wasm.numThreads = 1; // Safe without COOP/COEP headers on GitHub Pages

const BASE_URL = 'https://huggingface.co/maxime/pocket-tts-18m-onnx/resolve/main/english_18m_refl_2026-10';
const CACHE_NAME = 'mimic-pocket-tts-18m-v1';

const MODEL_FILES = [
  { key: 'bundle', name: 'bundle.json', bytes: 25000 },
  { key: 'bos', name: 'bos_before_voice.npy', bytes: 4200 },
  { key: 'tokenizer', name: 'tokenizer.model', bytes: 60000 },
  { key: 'flow', name: 'flow_lm_flow.onnx', bytes: 3200000 },
  { key: 'text', name: 'text_conditioner.onnx', bytes: 8400000 },
  { key: 'decoder', name: 'mimi_decoder.onnx', bytes: 10500000 },
  { key: 'main', name: 'flow_lm_main_int8.onnx', bytes: 13600000 },
  { key: 'encoder', name: 'mimi_encoder.onnx', bytes: 38800000 },
];

let ready = false;
let bundle = null;
let bosBeforeVoice = null; // Float32Array [512]
let tokenizer = null;
let sessions = null;
const speakerCache = new Map(); // id -> { data: Float32Array, frames: number }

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

/* ==========================================================================
   Minimal NumPy .npy Float32 Parser (for bos_before_voice.npy)
   ========================================================================== */
function parseNpyFloat32(buf) {
  const view = new DataView(buf);
  const major = view.getUint8(6);
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const dataOffset = (major === 1 ? 10 : 12) + headerLen;
  return new Float32Array(buf.slice(dataOffset));
}

/* ==========================================================================
   Pure-JS SentencePiece Unigram Tokenizer (parses tokenizer.model protobuf)
   ========================================================================== */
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
   Engine Loader (~71 MB total — fast & reliable on every browser!)
   ========================================================================== */
async function loadEngine() {
  if (ready) {
    self.postMessage({ type: 'load:complete', data: { device: 'wasm' } });
    return;
  }

  self.postMessage({
    type: 'load:status',
    data: { message: 'Downloading Pocket TTS 18M (~71 MB, cached locally)…', device: 'wasm' },
  });

  const expectedTotal = MODEL_FILES.reduce((s, f) => s + f.bytes, 0);
  const progressMap = new Map(MODEL_FILES.map((f) => [f.key, 0]));
  let lastEmit = 0;

  const emitProgress = (label, force = false) => {
    const now = performance.now();
    if (!force && now - lastEmit < 100) return;
    lastEmit = now;
    let sum = 0;
    for (const v of progressMap.values()) sum += v;
    const pct = Math.min(98, Math.round((sum / expectedTotal) * 100));
    const mb = (sum / 1048576).toFixed(0);
    const totMb = (expectedTotal / 1048576).toFixed(0);
    self.postMessage({
      type: 'load:progress',
      data: {
        file: `${label} · ${mb} / ${totMb} MB`,
        overallPercent: pct,
        compiling: false,
      },
    });
  };

  // Download all compact files in parallel
  const fetched = {};
  await Promise.all(
    MODEL_FILES.map(async (f) => {
      const url = `${BASE_URL}/${f.name}`;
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
      file: 'Initializing neural sessions (takes ~2 seconds)…',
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
  ready = true;

  self.postMessage({
    type: 'load:complete',
    data: { device: 'wasm' },
  });
}

/* ==========================================================================
   Voice Encoding (Mimi Audio Encoder -> 512-dim Speaker Conditioning Latents)
   ========================================================================== */
async function encodeSpeaker({ id, audioBuffer }) {
  if (!ready) throw new Error('Neural engine not loaded');
  if (speakerCache.has(id)) {
    self.postMessage({ type: 'encode:complete', data: { id, cached: true } });
    return;
  }

  const raw = new Float32Array(audioBuffer);
  // Pocket TTS Mimi encoder works best on 4–12s of clean 24kHz audio, padded to multiple of 1920
  const maxSamples = Math.min(raw.length, 24000 * 12);
  const frameSize = bundle.frame_size || 1920;
  const paddedLen = Math.max(frameSize, Math.ceil(maxSamples / frameSize) * frameSize);
  const audio = new Float32Array(paddedLen);
  audio.set(raw.subarray(0, maxSamples), 0);

  const audioTensor = new ort.Tensor('float32', audio, [1, 1, paddedLen]);
  const out = await sessions.encoder.run({ audio: audioTensor });
  const cond = out.conditioning; // [1, T_v, 512]
  const condData = cond.data;
  const tv = cond.dims[1];
  const dim = cond.dims[2];

  // Prepend bos_before_voice [1, 1, 512] if required by bundle
  let combined;
  let totalFrames;
  if (bundle.insert_bos_before_voice && bosBeforeVoice) {
    totalFrames = 1 + tv;
    combined = new Float32Array(totalFrames * dim);
    combined.set(bosBeforeVoice.subarray(0, dim), 0);
    combined.set(condData, dim);
  } else {
    totalFrames = tv;
    combined = new Float32Array(condData);
  }

  speakerCache.set(id, { data: combined, frames: totalFrames, dim });
  self.postMessage({ type: 'encode:complete', data: { id, cached: false } });
}

/* ==========================================================================
   Helper: Zero-initialized State Dicts & Gaussian Noise
   ========================================================================== */
function makeStates(stateSpecs, dynamicMap = {}) {
  const feeds = {};
  for (const spec of stateSpecs) {
    const shape = spec.shape.map((d, idx) => {
      if (d < 0 && spec.dynamic && spec.dynamic[String(idx)]) {
        return dynamicMap[spec.dynamic[String(idx)]];
      }
      return d;
    });
    const size = shape.reduce((a, b) => a * b, 1);
    if (spec.dtype === 'int64') {
      feeds[spec.name] = new ort.Tensor('int64', new BigInt64Array(size), shape);
    } else {
      feeds[spec.name] = new ort.Tensor('float32', new Float32Array(size), shape);
    }
  }
  return feeds;
}

function copyOutStates(stateSpecs, outObj) {
  const next = {};
  for (const spec of stateSpecs) {
    next[spec.name] = outObj[spec.output];
  }
  return next;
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
   Speech Synthesis (Prefill Voice -> Prefill Text -> Flow Loop -> Mimi Decode)
   ========================================================================== */
async function generateChunk({ requestId, chunkIndex, totalChunks, text, speakerId, exaggeration = 0.5 }) {
  if (!ready) throw new Error('Neural engine not loaded');
  const voice = speakerCache.get(speakerId);
  if (!voice) throw new Error('Voice profile not encoded');

  // Ensure natural punctuation & pad very short prompts slightly
  let clean = text.trim();
  if (!/[.!?]$/.test(clean)) clean += '.';
  const wordCount = clean.split(/\s+/).filter(Boolean).length;
  const tokenIds = tokenizer.encode(clean);
  const idArr = BigInt64Array.from(tokenIds.map((x) => BigInt(x)));

  // 1. Text conditioner -> [1, T_t, 512]
  const textOut = await sessions.text.run({
    token_ids: new ort.Tensor('int64', idArr, [1, idArr.length]),
  });
  const textEmb = textOut.embeddings;
  const tt = textEmb.dims[1];
  const dim = bundle.dims.text_embedding || 512;
  const latentDim = bundle.dims.latent || 32;

  // 2. Allocate flow LM KV cache sized for voice + text + max generated frames
  const maxSeconds = wordCount / (bundle.max_gen?.tokens_per_second || 3.0) + (bundle.max_gen?.padding_seconds || 2.0);
  const maxFrames = Math.min(220, Math.max(24, Math.ceil(maxSeconds * (bundle.frame_rate || 12.5))));
  const cacheLen = voice.frames + tt + maxFrames + 16;

  const mainSpecs = bundle.graphs.flow_lm_main.states;
  let states = makeStates(mainSpecs, { cache_len: cacheLen });

  // 3. Prefill YOUR VOICE conditioning into KV cache
  const emptySeq = new ort.Tensor('float32', new Float32Array(0), [1, 0, latentDim]);
  const voiceTensor = new ort.Tensor('float32', voice.data, [1, voice.frames, dim]);
  let res = await sessions.main.run({
    sequence: emptySeq,
    text_embeddings: voiceTensor,
    ...states,
  });
  states = copyOutStates(mainSpecs, res);

  // 4. Prefill text embeddings into KV cache
  res = await sessions.main.run({
    sequence: emptySeq,
    text_embeddings: textEmb,
    ...states,
  });
  states = copyOutStates(mainSpecs, res);

  // 5. Autoregressive 1-step drifting flow generation
  const emptyText = new ort.Tensor('float32', new Float32Array(0), [1, 0, dim]);
  let prevLatent = new Float32Array(latentDim);
  prevLatent.fill(NaN); // NaN = BOS latent frame

  // Map expressiveness slider (0..1.5, default 0.5) to Pocket TTS temperature (0.1..0.75, default 0.3)
  const temp = Math.max(0.08, Math.min(0.85, 0.12 + exaggeration * 0.36));
  const noiseScale = Math.sqrt(temp);
  const eosThresh = bundle.eos?.threshold ?? -1.0;
  const minFrames = bundle.eos?.min_frames ?? 6;
  const tailFrames = wordCount <= (bundle.eos?.frames_after_eos?.max_short_words ?? 4)
    ? (bundle.eos?.frames_after_eos?.short ?? 5)
    : (bundle.eos?.frames_after_eos?.long ?? 3);

  const latents = [];
  let eosStep = -1;

  for (let step = 0; step < maxFrames; step++) {
    res = await sessions.main.run({
      sequence: new ort.Tensor('float32', prevLatent, [1, 1, latentDim]),
      text_embeddings: emptyText,
      ...states,
    });
    states = copyOutStates(mainSpecs, res);

    const eosLogit = res.eos_logit.data[0];
    if (eosStep < 0 && step >= minFrames && eosLogit > eosThresh) {
      eosStep = step;
    }

    const flowOut = await sessions.flow.run({
      c: res.conditioning,
      x: new ort.Tensor('float32', randnArray(latentDim, noiseScale), [1, latentDim]),
    });
    const lat = new Float32Array(flowOut.latent.data);
    latents.push(lat);
    prevLatent = lat;

    if (eosStep >= 0 && step >= eosStep + tailFrames) break;
  }

  // 6. Decode all latent frames into 24 kHz audio via Mimi Decoder
  const nFrames = latents.length;
  const packed = new Float32Array(nFrames * latentDim);
  for (let i = 0; i < nFrames; i++) packed.set(latents[i], i * latentDim);

  const decSpecs = bundle.graphs.mimi_decoder.states;
  const decStates = makeStates(decSpecs);
  const decOut = await sessions.decoder.run({
    latent: new ort.Tensor('float32', packed, [1, nFrames, latentDim]),
    ...decStates,
  });

  const waveData = decOut.audio.data;
  const copy = waveData.buffer.slice(waveData.byteOffset, waveData.byteOffset + waveData.byteLength);
  self.postMessage(
    {
      type: 'generate:chunk',
      data: { requestId, chunkIndex, totalChunks, waveform: copy },
    },
    [copy]
  );
}

self.addEventListener('message', async (e) => {
  const { type, data } = e.data || {};
  try {
    switch (type) {
      case 'load':
        await loadEngine();
        break;
      case 'encode_speaker':
        await encodeSpeaker(data);
        break;
      case 'evict_speaker':
        if (data?.id) speakerCache.delete(data.id);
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
      data: { message: err?.message || String(err), requestId: data?.requestId },
    });
  }
});
