/* ==========================================================================
   audio.js — Studio Audio Utilities: 80 Hz Rumble High-Pass Filter, Gentle
   Noise Gate, 24 kHz Resampling, Loudness Leveling, Multi-Take Merging,
   Pitch/Speed Post-Processing, WAV Encoding, & Smart Sentence Chunking
   ========================================================================== */

export const SAMPLE_RATE = 24000;
export const MAX_REF_SECONDS = 45;

/**
 * Decode any Blob/ArrayBuffer (mic recording or uploaded file) to 24 kHz mono Float32Array,
 * apply studio mic pre-cleaning (80 Hz high-pass rumble filter + gentle noise gate + RMS/peak leveling),
 * trim leading/trailing silence, and cap cleanly at 45s.
 */
export async function decodeTo24kMono(blobOrBuffer, { studioClean = true } = {}) {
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

  if (studioClean) {
    // 1. 80 Hz high-pass filter removes low-end room rumble, desk thumps, and mic plosive sub-bass
    const hp = offline.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 80;
    hp.Q.value = 0.707;

    // 2. Gentle presence shelf (+1.5 dB around 3.2 kHz) for crisp consonant articulation
    const presence = offline.createBiquadFilter();
    presence.type = 'peaking';
    presence.frequency.value = 3200;
    presence.Q.value = 1.0;
    presence.gain.value = 1.5;

    src.connect(hp);
    hp.connect(presence);
    presence.connect(offline.destination);
  } else {
    src.connect(offline.destination);
  }

  src.start(0);
  const rendered = await offline.startRendering();
  let samples = rendered.getChannelData(0);

  if (studioClean) {
    samples = applyGentleNoiseGate(samples, SAMPLE_RATE);
  }
  const trimmed = trimSilence(samples, SAMPLE_RATE);
  const leveled = levelStudioAudio(trimmed, 0.16, 0.92);

  return {
    pcm: leveled,
    duration: leveled.length / SAMPLE_RATE,
  };
}

/**
 * Smooth frame-based noise gate that attenuates quiet laptop fan hiss between spoken words
 * without clipping soft consonants or breaths.
 */
function applyGentleNoiseGate(samples, sr) {
  const win = Math.floor(sr * 0.02); // 20ms windows
  const out = new Float32Array(samples.length);
  // Estimate noise floor from quietest 15% of windows
  const energies = [];
  for (let i = 0; i < samples.length; i += win) {
    const end = Math.min(samples.length, i + win);
    let sum = 0;
    for (let j = i; j < end; j++) sum += samples[j] * samples[j];
    energies.push(Math.sqrt(sum / Math.max(1, end - i)));
  }
  const sorted = energies.slice().sort((a, b) => a - b);
  const floor = sorted[Math.floor(sorted.length * 0.15)] || 0.002;
  const thresh = Math.min(0.022, Math.max(0.005, floor * 2.2));

  let gain = 1.0;
  let wIdx = 0;
  for (let i = 0; i < samples.length; i++) {
    if (i % win === 0) {
      wIdx = Math.min(energies.length - 1, (i / win) | 0);
    }
    const target = energies[wIdx] < thresh ? 0.18 : 1.0;
    // Fast attack, smooth release
    const alpha = target > gain ? 0.015 : 0.0018;
    gain += (target - gain) * alpha;
    out[i] = samples[i] * gain;
  }
  return out;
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

/**
 * RMS loudness leveling with soft peak protection so voice conditioning is consistent & rich.
 */
function levelStudioAudio(samples, targetRms = 0.16, maxPeak = 0.92) {
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    sumSq += s * s;
    const a = Math.abs(s);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / Math.max(1, samples.length));
  if (rms < 1e-4 || peak < 1e-4) return new Float32Array(samples);

  const rmsGain = targetRms / rms;
  const peakGain = maxPeak / peak;
  const gain = Math.min(4.5, rmsGain, peakGain);
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = Math.max(-1, Math.min(1, samples[i] * gain));
  }
  return out;
}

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

export function concatPCMWithPauses(chunks, pauseSec = 0.16, maxSeconds = null) {
  if (!chunks.length) return new Float32Array(0);
  const pauseSamples = Math.round(pauseSec * SAMPLE_RATE);
  let totalLen = chunks.reduce((s, c) => s + c.length, 0) + pauseSamples * Math.max(0, chunks.length - 1);
  if (maxSeconds) totalLen = Math.min(totalLen, Math.floor(maxSeconds * SAMPLE_RATE));

  const out = new Float32Array(totalLen);
  let offset = 0;
  for (let i = 0; i < chunks.length && offset < totalLen; i++) {
    const sliceLen = Math.min(chunks[i].length, totalLen - offset);
    out.set(chunks[i].subarray(0, sliceLen), offset);
    offset += sliceLen;
    if (i < chunks.length - 1) offset += pauseSamples;
  }
  return out;
}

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
