import React, { useState } from 'react';
import axios from 'axios';

const DEFAULT_PARAMS = {
  mode: 'fast',
  preset: null,
  colorHex: '#f4f6fa',
  intensity: 45,
  brightness: 0,
  contrast: 0,
  saturation: 0,
  temperature: 0,
  direction: 'top',
  relightSubject: false,
  exportFormat: 'webp',
  quality: 92,
};

const QUICK_PRESETS = [
  { id: 'studio', label: 'Studio', colorHex: '#f4f6fa', intensity: 35, brightness: 8, contrast: 6, saturation: -5, temperature: 0, direction: 'top' },
  { id: 'warm', label: 'Warm', colorHex: '#ffcf8c', intensity: 55, brightness: 5, contrast: 8, saturation: 10, temperature: 55, direction: 'left' },
  { id: 'cool', label: 'Cool', colorHex: '#9ecaff', intensity: 55, brightness: 2, contrast: 10, saturation: 5, temperature: -55, direction: 'right' },
  { id: 'neon', label: 'Neon', colorHex: '#7c3aed', intensity: 75, brightness: -10, contrast: 22, saturation: 35, temperature: -35, direction: 'radial' },
  { id: 'ambient', label: 'Ambient', colorHex: '#cbd5e1', intensity: 30, brightness: -6, contrast: -4, saturation: -12, temperature: -8, direction: 'center' },
  { id: 'sunset', label: 'Sunset', colorHex: '#fb7185', intensity: 65, brightness: 0, contrast: 14, saturation: 25, temperature: 45, direction: 'bottom' },
];

export default function BackgroundRelightPanel({ jobId, onToast }) {
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [undoStack, setUndoStack] = useState([]);
  const [redoStack, setRedoStack] = useState([]);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [meta, setMeta] = useState(null);
  const [busy, setBusy] = useState(false);

  const updateParam = (patch) => {
    setUndoStack((prev) => [...prev.slice(-19), params]);
    setRedoStack([]);
    setParams((prev) => ({ ...prev, ...patch }));
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const prevParams = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, params]);
    setUndoStack((u) => u.slice(0, -1));
    setParams(prevParams);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const nextParams = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, params]);
    setRedoStack((r) => r.slice(0, -1));
    setParams(nextParams);
  };

  const handleReset = () => {
    setUndoStack((prev) => [...prev.slice(-19), params]);
    setRedoStack([]);
    setParams(DEFAULT_PARAMS);
    setPreviewUrl(null);
    setMeta(null);
  };

  const runApply = async (overrideParams = null) => {
    if (!jobId) {
      onToast?.('warning', 'Load or finish a try-on job first.');
      return;
    }
    const p = overrideParams || params;
    setBusy(true);
    try {
      const resp = await axios.post('/api/studio/bg-relight/apply', { jobId, ...p });
      const url = resp.data.outputUrl || resp.data.relighted_image || resp.data.imageUrl;
      if (url) setPreviewUrl(`${url}?t=${Date.now()}`);
      setMeta({
        latencyMs: resp.data.latencyMs ?? (resp.data.processing_time_sec ? Math.round(resp.data.processing_time_sec * 1000) : null),
        cacheHit: Boolean(resp.data.maskCacheHit ?? resp.data.reusedCachedMask),
        resolution: resp.data.resolution || '—',
        fileSizeKb: resp.data.fileSizeKb ?? null,
        mode: resp.data.mode || p.mode,
      });
      onToast?.('success', `Background relighting applied (${p.mode === 'ai' ? 'IC-Light AI' : 'Fast OpenCV'}).`);
    } catch (err) {
      onToast?.('error', err.response?.data?.error || err.message || 'Background relight failed.');
    } finally {
      setBusy(false);
    }
  };

  const runExport = async () => {
    if (!jobId) {
      onToast?.('warning', 'Load or finish a try-on job first.');
      return;
    }
    setBusy(true);
    try {
      const resp = await axios.post('/api/studio/bg-relight/export', { jobId, ...params });
      const dl = resp.data.downloadUrl;
      if (dl) {
        const a = document.createElement('a');
        a.href = dl;
        a.download = `${jobId}_bg_relight.${params.exportFormat}`;
        a.click();
      }
      onToast?.('success', `Exported ${params.exportFormat.toUpperCase()} (${resp.data.fileSizeKb} KB).`);
    } catch (err) {
      onToast?.('error', err.response?.data?.error || err.message || 'Export failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="panel history-section">
      <div className="panel-title" style={{ flexWrap: 'wrap', gap: 10 }}>
        <span>High-Performance Background Relighting</span>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="button"
            className={params.mode === 'fast' ? 'btn btn-primary' : 'btn btn-secondary'}
            style={{ width: 'auto', padding: '5px 12px', fontSize: 12 }}
            onClick={() => updateParam({ mode: 'fast' })}
          >
            Fast Mode (OpenCV)
          </button>
          <button
            type="button"
            className={params.mode === 'ai' ? 'btn btn-primary' : 'btn btn-secondary'}
            style={{ width: 'auto', padding: '5px 12px', fontSize: 12 }}
            onClick={() => updateParam({ mode: 'ai' })}
          >
            Advanced AI (IC-Light)
          </button>
        </div>
      </div>

      {/* Quick Presets */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(110px, 1fr))', gap: 8, marginBottom: 14 }}>
        {QUICK_PRESETS.map((pr) => (
          <button
            key={pr.id}
            type="button"
            className={params.preset === pr.id ? 'btn btn-primary' : 'btn btn-secondary'}
            style={{ padding: '7px 10px', fontSize: 12 }}
            onClick={() => {
              const next = { ...params, preset: pr.id, colorHex: pr.colorHex, intensity: pr.intensity, brightness: pr.brightness, contrast: pr.contrast, saturation: pr.saturation, temperature: pr.temperature, direction: pr.direction };
              updateParam({ preset: pr.id, colorHex: pr.colorHex, intensity: pr.intensity, brightness: pr.brightness, contrast: pr.contrast, saturation: pr.saturation, temperature: pr.temperature, direction: pr.direction });
              if (jobId && params.mode === 'fast') runApply(next);
            }}
          >
            {pr.label}
          </button>
        ))}
      </div>

      {/* Controls Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 12, marginBottom: 14, alignItems: 'center' }}>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: 8 }}>
          RGB Color:
          <input type="color" value={params.colorHex} onChange={(e) => updateParam({ colorHex: e.target.value, preset: null })} style={{ height: 28, width: 46, border: 'none', background: 'transparent', cursor: 'pointer' }} />
          <span style={{ fontSize: 11, color: '#94a3b8' }}>{params.colorHex}</span>
        </label>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>
          Intensity: {params.intensity}%
          <input type="range" min="0" max="100" value={params.intensity} onChange={(e) => updateParam({ intensity: Number(e.target.value), preset: null })} style={{ width: '100%', accentColor: '#6366f1' }} />
        </label>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>
          Brightness: {params.brightness}
          <input type="range" min="-100" max="100" value={params.brightness} onChange={(e) => updateParam({ brightness: Number(e.target.value), preset: null })} style={{ width: '100%', accentColor: '#6366f1' }} />
        </label>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>
          Contrast: {params.contrast}
          <input type="range" min="-100" max="100" value={params.contrast} onChange={(e) => updateParam({ contrast: Number(e.target.value), preset: null })} style={{ width: '100%', accentColor: '#6366f1' }} />
        </label>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>
          Saturation: {params.saturation}
          <input type="range" min="-100" max="100" value={params.saturation} onChange={(e) => updateParam({ saturation: Number(e.target.value), preset: null })} style={{ width: '100%', accentColor: '#6366f1' }} />
        </label>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>
          Temperature: {params.temperature}
          <input type="range" min="-100" max="100" value={params.temperature} onChange={(e) => updateParam({ temperature: Number(e.target.value), preset: null })} style={{ width: '100%', accentColor: '#6366f1' }} />
        </label>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>
          Light Direction
          <select className="ba-pair-select" value={params.direction} onChange={(e) => updateParam({ direction: e.target.value, preset: null })}>
            <option value="top">Top</option>
            <option value="left">Left</option>
            <option value="right">Right</option>
            <option value="bottom">Bottom</option>
            <option value="center">Center</option>
            <option value="radial">Radial Glow</option>
            <option value="linear">Diagonal Linear</option>
          </select>
        </label>
        <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>
          Export Format
          <select className="ba-pair-select" value={params.exportFormat} onChange={(e) => updateParam({ exportFormat: e.target.value })}>
            <option value="webp">WebP (Smallest)</option>
            <option value="png">PNG (Lossless)</option>
            <option value="jpg">JPG (Compatible)</option>
          </select>
        </label>
      </div>

      {/* Actions */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', marginBottom: previewUrl ? 14 : 0 }}>
        <button type="button" className="btn btn-primary" style={{ width: 'auto', padding: '8px 18px', fontSize: 13 }} disabled={busy || !jobId} onClick={() => runApply()}>
          {busy ? 'Applying...' : 'Apply'}
        </button>
        <button type="button" className="btn btn-secondary" style={{ width: 'auto', padding: '8px 14px', fontSize: 12 }} disabled={busy || undoStack.length === 0} onClick={handleUndo}>
          Undo
        </button>
        <button type="button" className="btn btn-secondary" style={{ width: 'auto', padding: '8px 14px', fontSize: 12 }} disabled={busy || redoStack.length === 0} onClick={handleRedo}>
          Redo
        </button>
        <button type="button" className="btn btn-secondary" style={{ width: 'auto', padding: '8px 14px', fontSize: 12 }} disabled={busy} onClick={handleReset}>
          Reset
        </button>
        <button type="button" className="btn btn-secondary" style={{ width: 'auto', padding: '8px 16px', fontSize: 12 }} disabled={busy || !jobId} onClick={runExport}>
          Export {params.exportFormat.toUpperCase()}
        </button>
        {meta && (
          <span style={{ fontSize: 11, color: '#94a3b8' }}>
            {meta.mode} · <strong style={{ color: '#e2e8f0' }}>{meta.latencyMs}ms</strong> · Mask cache: <strong style={{ color: '#34d399' }}>{meta.cacheHit ? 'HIT' : 'MISS'}</strong> · {meta.resolution}
            {meta.fileSizeKb ? ` · ${meta.fileSizeKb} KB` : ''}
          </span>
        )}
      </div>

      {previewUrl && (
        <div style={{ borderRadius: 12, overflow: 'hidden', border: '1px solid rgba(148,163,184,0.24)', maxWidth: 460, background: '#0b0f19' }}>
          <img src={previewUrl} loading="lazy" decoding="async" alt="Background relighting preview" style={{ width: '100%', display: 'block' }} />
        </div>
      )}
    </section>
  );
}
