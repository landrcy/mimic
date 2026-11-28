/* ==========================================================================
   audio.js — Studio Audio Utilities: 24 kHz Resampling, Trim/Normalize,
   Pitch/Speed Post-Processing, WAV Encoding, & Smart Sentence Chunking
   ========================================================================== */

export const SAMPLE_RATE = 24000;
const MAX_REF_SECONDS = 20;

/**
 * Decode any Blob/ArrayBuffer (mic recording or uploaded file) to 24 kHz mono Float32Array,
 * trim leading/trailing silence, normalize peak level cleanly, and cap at 20s for Chatterbox.
 */
export async function decodeTo24kMono(blobOrBuffer) {
  const arrayBuf = blobOrBuffer instanceof ArrayBuffer
    ? blobOrBuffer
    : await blobOrBuffer.arrayBuffer();

  const tempCtx = new (window.AudioContext || window.webkitAudioContext)();
  let decoded;
  try {
    decoded = await tempCtx.decodeAudioData(arrayBuf.slice(0));
  } finally {
    await tempCtx.close().catch(() => {});
  }

  const targetDuration = Math.min(decoded.duration, MAX_REF_SECONDS);
  const frameCount = Math.max(1, Math.ceil(targetDuration * SAMPLE_RATE));
  const offline = new OfflineAudioContext(1, frameCount, SAMPLE_RATE);

  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);

  const rendered = await offline.startRendering();
  const raw = rendered.getChannelData(0);
  const trimmed = trimSilence(raw, SAMPLE_RATE);
  const normalized = normalizeAudio(trimmed, 0.92);

  return {
    pcm: normalized,
    duration: normalized.length / SAMPLE_RATE,
  };
}

function trimSilence(samples, sr) {
  const threshold = 0.008;
  const pad = Math.floor(sr * 0.08);
  let start = 0;
  let end = samples.length - 1;
  while (start < samples.length && Math.abs(samples[start]) < threshold) start++;
  while (end > start && Math.abs(samples[end]) < threshold) end--;
  if (end - start < sr * 0.4) return new Float32Array(samples);
  start = Math.max(0, start - pad);
  end = Math.min(samples.length, end + pad);
  return samples.slice(start, end);
}

function normalizeAudio(samples, targetPeak = 0.92) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-4) return new Float32Array(samples);
  const gain = Math.min(4.0, targetPeak / peak);
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = Math.max(-1, Math.min(1, samples[i] * gain));
  }
  return out;
}

/**
 * Apply Speed (0.75..1.35) and Pitch (-6..+6 semitones) smoothly into a new 24 kHz Float32Array.
 * Uses clean offline resampling when pitch/speed deviate from neutral.
 */
export async function processSpeechPCM(pcm, { speed = 1.0, pitchSemitones = 0 } = {}) {
  const rate = Math.max(0.5, Math.min(2.0, speed * Math.pow(2, pitchSemitones / 12)));
  if (Math.abs(rate - 1.0) < 0.005) return pcm;

  const outLen = Math.max(1, Math.ceil(pcm.length / rate));
  const offline = new OfflineAudioContext(1, outLen, SAMPLE_RATE);
  const buf = offline.createBuffer(1, pcm.length, SAMPLE_RATE);
  buf.copyToChannel(pcm, 0);

  const src = offline.createBufferSource();
  src.buffer = buf;
  src.playbackRate.value = rate;
  src.connect(offline.destination);
  src.start(0);

  const rendered = await offline.startRendering();
  return new Float32Array(rendered.getChannelData(0));
}

export function concatPCMWithPauses(chunks, pauseSec = 0.16) {
  if (!chunks.length) return new Float32Array(0);
  const pauseSamples = Math.round(pauseSec * SAMPLE_RATE);
  const totalLen = chunks.reduce((s, c) => s + c.length, 0) + pauseSamples * Math.max(0, chunks.length - 1);
  const out = new Float32Array(totalLen);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    out.set(chunks[i], offset);
    offset += chunks[i].length;
    if (i < chunks.length - 1) offset += pauseSamples;
  }
  return out;
}

/**
 * Encode mono 24 kHz Float32Array to standard 16-bit PCM .WAV Blob.
 */
export function encodeWAV(float32Array, sampleRate = SAMPLE_RATE) {
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
  const blockAlign = numChannels * (bitsPerSample / 8);
  const dataSize = float32Array.length * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < float32Array.length; i++) {
    const s = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Split long paragraphs into natural <= 190-char chunks along sentence boundaries.
 */
export function chunkText(rawText, maxChars = 190) {
  const cleaned = (rawText || '').replace(/\s+/g, ' ').trim();
  if (!cleaned) return [];
  const sentences = cleaned.match(/[^.!?]+[.!?]*\s*/g) || [cleaned];
  const chunks = [];
  let current = '';

  for (const rawS of sentences) {
    const s = rawS.trim();
    if (!s) continue;
    if ((current + ' ' + s).trim().length <= maxChars) {
      current = (current + ' ' + s).trim();
    } else {
      if (current) chunks.push(current);
      if (s.length <= maxChars) {
        current = s;
      } else {
        // Hard-wrap an extra-long sentence on word boundaries
        const words = s.split(' ');
        let part = '';
        for (const w of words) {
          if ((part + ' ' + w).trim().length <= maxChars) {
            part = (part + ' ' + w).trim();
          } else {
            if (part) chunks.push(part);
            part = w;
          }
        }
        current = part;
      }
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

export function formatTime(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}
