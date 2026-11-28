/* ==========================================================================
   tts-worker.js — Off-Main-Thread Chatterbox ONNX Neural Voice Cloning Worker
   Runs 100% client-side in WebGPU (with automatic WASM fallback).
   ========================================================================== */

import { ChatterboxModel, AutoProcessor, Tensor } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.0.0-next.2/+esm';

const MODEL_ID = 'onnx-community/chatterbox-ONNX';

let model = null;
let processor = null;
let activeDevice = null;
const speakerCache = new Map();

async function checkWebGPU() {
  if (!navigator.gpu) return { available: false, reason: 'WebGPU unavailable' };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { available: false, reason: 'No GPU adapter' };
    return { available: true };
  } catch (err) {
    return { available: false, reason: err.message };
  }
}

const DTYPE_CONFIGS = {
  wasm: {
    embed_tokens: 'fp32',
    speech_encoder: 'fp32',
    language_model: 'q4',
    conditional_decoder: 'fp32',
  },
  webgpu: {
    embed_tokens: 'fp32',
    speech_encoder: 'fp32',
    language_model: 'q4f16',
    conditional_decoder: 'fp32',
  },
};

async function loadEngine(requestedDevice) {
  if (model && processor) {
    self.postMessage({ type: 'load:complete', data: { device: activeDevice } });
    return;
  }

  const gpu = await checkWebGPU();
  const useDevice = requestedDevice || (gpu.available ? 'webgpu' : 'wasm');
  const useDtype = DTYPE_CONFIGS[useDevice] || DTYPE_CONFIGS.wasm;

  self.postMessage({
    type: 'load:status',
    data: { message: `Loading neural processor (${useDevice.toUpperCase()})…`, device: useDevice },
  });

  const fileProgress = new Map();
  const progress_callback = (info) => {
    if (info && info.file) {
      if (info.status === 'progress' && typeof info.progress === 'number') {
        fileProgress.set(info.file, info.progress);
      } else if (info.status === 'done') {
        fileProgress.set(info.file, 100);
      }
      let sum = 0;
      for (const v of fileProgress.values()) sum += v;
      const overall = fileProgress.size ? Math.min(99, Math.round(sum / fileProgress.size)) : 0;
      self.postMessage({
        type: 'load:progress',
        data: {
          file: info.file,
          status: info.status,
          filePercent: typeof info.progress === 'number' ? Math.round(info.progress) : (info.status === 'done' ? 100 : 0),
          overallPercent: overall,
          loaded: info.loaded || 0,
          total: info.total || 0,
        },
      });
    }
  };

  processor = await AutoProcessor.from_pretrained(MODEL_ID, { progress_callback });

  try {
    model = await ChatterboxModel.from_pretrained(MODEL_ID, {
      device: useDevice,
      dtype: useDtype,
      progress_callback,
    });
    activeDevice = useDevice;
  } catch (err) {
    if (useDevice === 'webgpu') {
      self.postMessage({
        type: 'load:status',
        data: { message: 'WebGPU unavailable for session — falling back to WASM…', device: 'wasm' },
      });
      model = await ChatterboxModel.from_pretrained(MODEL_ID, {
        device: 'wasm',
        dtype: DTYPE_CONFIGS.wasm,
        progress_callback,
      });
      activeDevice = 'wasm';
    } else {
      throw err;
    }
  }

  self.postMessage({
    type: 'load:complete',
    data: { device: activeDevice, webgpu: gpu.available },
  });
}

async function encodeSpeaker({ id, audioBuffer }) {
  if (!model) throw new Error('Neural engine not loaded yet');
  if (speakerCache.has(id)) {
    self.postMessage({ type: 'encode:complete', data: { id, cached: true } });
    return;
  }
  const pcm = new Float32Array(audioBuffer);
  const audioTensor = new Tensor('float32', pcm, [1, pcm.length]);
  const embeddings = await model.encode_speech(audioTensor);
  speakerCache.set(id, embeddings);
  self.postMessage({ type: 'encode:complete', data: { id, cached: false } });
}

async function generateChunk({ requestId, chunkIndex, totalChunks, text, speakerId, exaggeration = 0.5 }) {
  if (!model || !processor) throw new Error('Neural engine not loaded');
  const speakerEmbeddings = speakerCache.get(speakerId);
  if (!speakerEmbeddings) throw new Error('Voice profile not encoded in engine');

  const inputs = await processor._call(text);
  const waveform = await model.generate({
    ...inputs,
    ...speakerEmbeddings,
    exaggeration,
    max_new_tokens: 280,
  });

  const data = waveform.data;
  const copy = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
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
      case 'check_webgpu': {
        const res = await checkWebGPU();
        self.postMessage({ type: 'check_webgpu:complete', data: res });
        break;
      }
      case 'load':
        await loadEngine(data?.device);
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
