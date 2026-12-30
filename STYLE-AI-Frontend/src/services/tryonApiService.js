/* ==========================================================================
   STYLE AI — Centralized Real AI Virtual Try-On API Service
   Connects to Node.js Express + SQLite (4000) -> Python FastAPI (8000)
   ========================================================================== */

const API_BASE = '/api';

async function parseJsonSafe(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export async function checkBackendHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return parseJsonSafe(res);
}

export async function detectGarmentCategory(clothingFile) {
  const fd = new FormData();
  fd.append('clothingImage', clothingFile);
  const res = await fetch(`${API_BASE}/tryon/detect-category`, {
    method: 'POST',
    body: fd,
  });
  return parseJsonSafe(res);
}

export async function uploadTryOnImages(personFile, clothingFile) {
  const fd = new FormData();
  fd.append('personImage', personFile);
  fd.append('clothingImage', clothingFile);
  const res = await fetch(`${API_BASE}/tryon/upload`, {
    method: 'POST',
    body: fd,
  });
  return parseJsonSafe(res);
}

export async function startTryOnJob({ personImagePath, clothingImagePath, garmentCategory = 'auto' }) {
  const res = await fetch(`${API_BASE}/tryon/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ personImagePath, clothingImagePath, garmentCategory }),
  });
  return parseJsonSafe(res);
}

export async function getJobStatus(jobId) {
  const res = await fetch(`${API_BASE}/tryon/job/${encodeURIComponent(jobId)}`);
  return parseJsonSafe(res);
}

export async function getJobResult(jobId) {
  const res = await fetch(`${API_BASE}/tryon/result/${encodeURIComponent(jobId)}`);
  return parseJsonSafe(res);
}

export async function getTryOnHistory({ page = 1, limit = 10, search = '', status = '' } = {}) {
  const params = new URLSearchParams({ page: String(page), limit: String(limit) });
  if (search) params.set('search', search);
  if (status) params.set('status', status);
  const res = await fetch(`${API_BASE}/tryon/history?${params.toString()}`);
  return parseJsonSafe(res);
}

export async function deleteTryOnJob(jobId) {
  const res = await fetch(`${API_BASE}/tryon/history/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
  });
  return parseJsonSafe(res);
}

export async function restoreTryOnJob(jobId) {
  const res = await fetch(`${API_BASE}/tryon/history/${encodeURIComponent(jobId)}/restore`, {
    method: 'POST',
  });
  return parseJsonSafe(res);
}

export async function applyRelightPreset({ jobId, lighting_preset, intensity = 80 }) {
  const res = await fetch(`${API_BASE}/relight`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ jobId, lighting_preset, intensity }),
  });
  return parseJsonSafe(res);
}

export async function resetRelight(jobId) {
  const res = await fetch(`${API_BASE}/studio/relight/reset`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ jobId }),
  });
  return parseJsonSafe(res);
}

export function subscribeToJobEvents(jobId, { onSnapshot, onStageUpdate, onCompleted, onFailed, onError } = {}) {
  const es = new EventSource(`${API_BASE}/events/${encodeURIComponent(jobId)}`);
  es.addEventListener('snapshot', (e) => {
    try { onSnapshot?.(JSON.parse(e.data)); } catch {}
  });
  es.addEventListener('stage_update', (e) => {
    try { onStageUpdate?.(JSON.parse(e.data)); } catch {}
  });
  es.addEventListener('job_completed', (e) => {
    try { onCompleted?.(JSON.parse(e.data)); } catch {}
  });
  es.addEventListener('job_failed', (e) => {
    try { onFailed?.(JSON.parse(e.data)); } catch {}
  });
  es.onerror = (err) => onError?.(err);
  return () => es.close();
}

export function getDownloadUrl(jobId, stage = 'final') {
  return `${API_BASE}/tryon/download/${encodeURIComponent(jobId)}?stage=${encodeURIComponent(stage)}`;
}
