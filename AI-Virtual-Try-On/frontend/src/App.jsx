import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import axios from 'axios';

const ToastContainer = lazy(() => import('./components/ToastContainer.jsx'));
const BackgroundRelightPanel = lazy(() => import('./components/BackgroundRelightPanel.jsx'));

const STAGE_META = [
  { key: 'YOLOv8', title: '1. YOLOv8 - Person Detection' },
  { key: 'DWPose', title: '2. DWPose - Body Pose Detection' },
  { key: 'SCHP', title: '3. SCHP - Human Segmentation' },
  { key: 'DensePose', title: '4. DensePose - Body Mapping' },
  { key: 'Leffa', title: '5. Leffa - Virtual Try-On' },
  { key: 'Real-ESRGAN', title: '6. Real-ESRGAN - x2 Enhancement' },
  { key: 'GFPGAN', title: '7. GFPGAN - Face Restoration (Conditional)' },
  { key: 'OpenCV-Enhance', title: '8. OpenCV - Final Polish & Metrics' },
  { key: 'Studio-Background', title: '9. Studio-Background - White Infinity Studio' },
];

function BeforeAfterSlider({ beforeUrl, afterUrl, beforeLabel, afterLabel }) {
  const [sliderPos, setSliderPos] = useState(50);

  return (
    <div>
      <div className="ba-slider-wrap">
        <div className="ba-layer">
          <img src={afterUrl} alt={afterLabel} />
        </div>
        <div
          className="ba-layer"
          style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
        >
          <img src={beforeUrl} alt={beforeLabel} />
        </div>
        <div className="ba-divider" style={{ left: `${sliderPos}%` }}>
          <div className="ba-handle">↔</div>
        </div>
        <span className="ba-tag ba-tag-left">{beforeLabel}</span>
        <span className="ba-tag ba-tag-right">{afterLabel}</span>
      </div>
      <input
        aria-label="Before and after comparison slider"
        className="ba-range"
        type="range"
        min="0"
        max="100"
        value={sliderPos}
        onChange={(e) => setSliderPos(Number(e.target.value))}
      />
    </div>
  );
}

const STATUS_LABELS = {
  queued: 'Queued',
  waiting: 'Waiting',
  running: 'Running',
  completed: 'Completed',
  failed: 'Failed',
  skipped: 'Skipped',
};

function formatTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleTimeString();
}

function toAssetUrl(relPath) {
  if (!relPath) return null;
  const normalized = relPath.replace(/\\/g, '/').replace(/^\/+/, '');
  return `/${normalized}`;
}

function createEmptyExecutions() {
  return STAGE_META.map((s) => ({
    model_name: s.key,
    status: 'waiting',
    started_at: null,
    completed_at: null,
    duration: null,
    output_path: null,
    error_message: null,
  }));
}

export default function App() {
  const [personFiles, setPersonFiles] = useState([]);
  const [clothingFiles, setClothingFiles] = useState([]);
  const [garmentCategory, setGarmentCategory] = useState('auto');
  const [detectedCategoryInfo, setDetectedCategoryInfo] = useState(null);
  const [isDetectingCategory, setIsDetectingCategory] = useState(false);
  const [personLocalPreview, setPersonLocalPreview] = useState(null);
  const [clothingLocalPreview, setClothingLocalPreview] = useState(null);

  const [currentJob, setCurrentJob] = useState(null);
  const [queueItems, setQueueItems] = useState([]);
  const [prefetchInfo, setPrefetchInfo] = useState(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [uiError, setUiError] = useState('');
  const [sseConnected, setSseConnected] = useState(false);
  const [health, setHealth] = useState(null);
  const [history, setHistory] = useState([]);
  const [historyPage, setHistoryPage] = useState(1);
  const [historyPagination, setHistoryPagination] = useState({ page: 1, limit: 20, total: 0, totalPages: 1, hasNext: false, hasPrev: false });
  const [toasts, setToasts] = useState([]);

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback((type, message, opts = {}) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, type, message, ...opts }]);
  }, []);
  const [showCompare, setShowCompare] = useState(false);
  const [compareMode, setCompareMode] = useState('person_vs_final');
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [showSavedOutputs, setShowSavedOutputs] = useState(false);
  const [studioActivePreset, setStudioActivePreset] = useState('natural');
  const [studioIntensity, setStudioIntensity] = useState(100);
  const [studioBaseUrl, setStudioBaseUrl] = useState(null);
  const [studioResultUrl, setStudioResultUrl] = useState(null);
  const [studioMeta, setStudioMeta] = useState(null);
  const [studioError, setStudioError] = useState('');
  const [isApplyingStudio, setIsApplyingStudio] = useState(false);
  const [finalImageVersion, setFinalImageVersion] = useState(0);
  const studioReqSeq = useRef(0);
  const intensityTimerRef = useRef(null);

  const personFile = personFiles[0] || null;
  const clothingFile = clothingFiles[0] || null;
  const batchPairCount = useMemo(() => {
    const p = personFiles.length;
    const c = clothingFiles.length;
    if (p === 0 || c === 0) return 0;
    if (p === c) return p;
    if (p === 1) return c;
    if (c === 1) return p;
    return Math.min(20, p * c);
  }, [personFiles.length, clothingFiles.length]);

  const eventSourceRef = useRef(null);

  const fetchQueue = async () => {
    try {
      const resp = await axios.get('/api/tryon/queue');
      setQueueItems(resp.data.queue || []);
      setPrefetchInfo(resp.data.prefetch || null);
      return resp.data;
    } catch {
      return null;
    }
  };

  const fetchHealth = async () => {
    try {
      const resp = await axios.get('/api/health');
      setHealth(resp.data);
    } catch {
      setHealth({ status: 'unavailable', python: { status: 'unavailable' } });
    }
  };

  const fetchHistory = async (page = historyPage) => {
    try {
      const resp = await axios.get(`/api/tryon/history?page=${page}&limit=20`);
      setHistory(resp.data.jobs || []);
      if (resp.data.pagination) {
        setHistoryPagination(resp.data.pagination);
        setHistoryPage(resp.data.pagination.page);
      }
    } catch {
      // Ignore history fetch errors if server is starting up
    }
  };

  const handleDeleteHistoryJob = async (jobId) => {
    try {
      await axios.delete(`/api/tryon/history/${encodeURIComponent(jobId)}`);
      await fetchHistory(historyPage);
      pushToast('success', `Removed ${jobId} from history.`, {
        title: 'Deleted',
        durationMs: 7000,
        onUndo: async () => {
          try {
            await axios.post(`/api/tryon/history/${encodeURIComponent(jobId)}/restore`);
            await fetchHistory(historyPage);
            pushToast('info', `Restored ${jobId}.`);
          } catch {
            pushToast('error', `Could not restore ${jobId}.`);
          }
        },
      });
    } catch {
      pushToast('error', `Could not delete ${jobId}.`);
    }
  };

  useEffect(() => {
    fetchHealth();
    fetchHistory();
    fetchQueue();
    const timer = setInterval(fetchQueue, 8000);
    return () => {
      clearInterval(timer);
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, []);

  useEffect(() => {
    if (!personFile) {
      setPersonLocalPreview(null);
      return undefined;
    }
    const url = URL.createObjectURL(personFile);
    setPersonLocalPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [personFile]);

  useEffect(() => {
    if (!clothingFile) {
      setClothingLocalPreview(null);
      setDetectedCategoryInfo(null);
      return undefined;
    }
    const url = URL.createObjectURL(clothingFile);
    setClothingLocalPreview(url);

    // Automatically detect garment category whenever a clothing image is selected
    let cancelled = false;
    const detect = async () => {
      setIsDetectingCategory(true);
      try {
        const fd = new FormData();
        fd.append('clothingImage', clothingFile);
        const resp = await axios.post('/api/tryon/detect-category', fd, {
          headers: { 'Content-Type': 'multipart/form-data' },
        });
        if (!cancelled) {
          setDetectedCategoryInfo(resp.data);
        }
      } catch {
        if (!cancelled) setDetectedCategoryInfo(null);
      } finally {
        if (!cancelled) setIsDetectingCategory(false);
      }
    };
    detect();

    return () => {
      cancelled = true;
      URL.revokeObjectURL(url);
    };
  }, [clothingFile]);

  const connectSse = (jobId) => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    const es = new EventSource(`/api/events/${encodeURIComponent(jobId)}`);
    eventSourceRef.current = es;

    es.onopen = () => {
      setSseConnected(true);
    };

    es.addEventListener('snapshot', (e) => {
      const data = JSON.parse(e.data);
      setCurrentJob(data);
    });

    es.addEventListener('stage_update', (e) => {
      const data = JSON.parse(e.data);
      if (data.job) {
        setCurrentJob(data.job);
      }
    });

    es.addEventListener('job_completed', async (e) => {
      const data = JSON.parse(e.data);
      setCurrentJob(data);
      fetchHistory();
      es.close();
      setSseConnected(false);
      const q = await fetchQueue();
      if (q?.activeJob && q.activeJob.job_id !== data.job_id) {
        connectSse(q.activeJob.job_id);
      }
    });

    es.addEventListener('job_failed', async (e) => {
      const data = JSON.parse(e.data);
      setCurrentJob(data);
      fetchHistory();
      es.close();
      setSseConnected(false);
      const q = await fetchQueue();
      if (q?.activeJob && q.activeJob.job_id !== data.job_id) {
        connectSse(q.activeJob.job_id);
      }
    });

    es.onerror = () => {
      setSseConnected(false);
      // EventSource automatically reconnects and receives a fresh 'snapshot' event
    };
  };

  const handleStartProcessing = async () => {
    setUiError('');
    if (personFiles.length === 0) {
      setUiError('Please upload a person image.');
      return;
    }
    if (clothingFiles.length === 0) {
      setUiError('Please select at least 1 clothing image.');
      return;
    }

    setIsSubmitting(true);
    try {
      const formData = new FormData();
      for (const f of personFiles) formData.append('personImages', f);
      for (const f of clothingFiles) formData.append('clothingImages', f);

      const uploadResp = await axios.post('/api/tryon/upload-batch', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      const batchResp = await axios.post('/api/tryon/batch/start', {
        items: uploadResp.data.pairs.map((p) => ({
          personImagePath: p.personImagePath,
          clothingImagePath: p.clothingImagePath,
          garmentCategory,
        })),
        garmentCategory,
      });

      const createdJobs = batchResp.data.jobs || [];
      setQueueItems(batchResp.data.queue || []);
      const firstRunning =
        createdJobs.find((j) => j.status === 'running') || createdJobs[0] || null;
      if (firstRunning && (!currentJob || currentJob.status !== 'running')) {
        setCurrentJob(firstRunning);
        connectSse(firstRunning.job_id);
      }
      fetchHistory();
    } catch (err) {
      const msg =
        err.response?.data?.error || err.message || 'Failed to enqueue AI processing.';
      setUiError(msg);
      if (err.response?.data?.job) {
        setCurrentJob(err.response.data.job);
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleCancelQueued = async (jobId) => {
    setUiError('');
    try {
      const resp = await axios.post(`/api/tryon/queue/cancel/${encodeURIComponent(jobId)}`);
      setQueueItems(resp.data.queue || []);
      fetchHistory();
    } catch (err) {
      setUiError(err.response?.data?.error || 'Could not cancel queued job.');
    }
  };

  const handleRetry = async () => {
    if (!currentJob?.job_id) return;
    setUiError('');
    setIsSubmitting(true);
    try {
      const resp = await axios.post(`/api/tryon/retry/${encodeURIComponent(currentJob.job_id)}`);
      setCurrentJob(resp.data.job);
      connectSse(currentJob.job_id);
    } catch (err) {
      setUiError(err.response?.data?.error || err.message || 'Retry failed.');
      if (err.response?.data?.job) {
        setCurrentJob(err.response.data.job);
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleApplyLightingPreset = async (presetName, customIntensity = studioIntensity) => {
    if (!currentJob?.job_id) {
      setStudioError('Run or load a completed try-on job first to apply IC-Light studio lighting.');
      return;
    }
    if (currentJob.status !== 'completed') {
      setStudioError('Wait for the try-on job to finish before applying lighting presets.');
      return;
    }
    const jobId = currentJob.job_id;
    const seq = ++studioReqSeq.current;
    const prevPreset = studioActivePreset;
    setStudioError('');
    setUiError('');
    setStudioActivePreset(presetName);
    setIsApplyingStudio(true);
    try {
      const resp =
        presetName === 'reset'
          ? await axios.post('/api/studio/relight/reset', { jobId })
          : await axios.post(
              '/api/relight',
              {
                jobId,
                lighting_preset: presetName,
                intensity: Number(customIntensity),
              },
              { timeout: 600000 }
            );
      if (seq !== studioReqSeq.current) return;
      const ts = Date.now();
      const relUrl = resp.data.relighted_image || resp.data.imageUrl || resp.data.outputUrl || resp.data.finalOutputUrl;
      if (!relUrl) {
        throw new Error('The lighting service returned no image URL.');
      }
      setStudioResultUrl(`${relUrl}${relUrl.includes('?') ? '&' : '?'}t=${ts}`);
      setStudioBaseUrl(
        resp.data.baseImageUrl
          ? `${resp.data.baseImageUrl}${resp.data.baseImageUrl.includes('?') ? '&' : '?'}t=${ts}`
          : null
      );
      setStudioMeta({
        presetLabel: resp.data.presetLabel || presetName,
        reusedMask: Boolean(resp.data.reusedCachedMask ?? resp.data.reused_cached_mask),
        maskSource: resp.data.maskSource || resp.data.mask_source || 'cached_birefnet_mask',
        bgPreserved: resp.data.original_background_preserved ?? false,
        bgMaxDiff: resp.data.background_max_pixel_diff ?? 0,
        bgMeanDiff: resp.data.background_mean_pixel_diff ?? 0,
        bgChanged: Boolean(resp.data.background_changed),
        bgPresetApplied: resp.data.background_lighting_applied ?? true,
        personColorsPreserved: resp.data.person_colors_preserved ?? true,
        fgChromaDiff: resp.data.meanFgChromaDiff ?? 0,
        intensity: resp.data.intensity ?? customIntensity,
        engine: resp.data.engine || 'ic_light_sd15_fc',
        cached: Boolean(resp.data.cached),
        device: resp.data.device || 'cuda',
        timeSec: resp.data.processing_time_sec,
        updatesFinalOutput: Boolean(resp.data.updatesFinalOutput),
        fixedBgHex: resp.data.fixedBackgroundHex || '#FFFFFF',
        resolution: resp.data.resolution || '-',
      });
      // The relit result replaces 09_studio_final.png (the final output) — refresh the main preview.
      setFinalImageVersion((v) => v + 1);
    } catch (err) {
      if (seq !== studioReqSeq.current) return;
      setStudioActivePreset(prevPreset);
      const msg = err.response?.data?.detail || err.response?.data?.error || err.message || 'IC-Light relighting failed.';
      setStudioError(msg);
      setUiError(msg);
    } finally {
      if (seq === studioReqSeq.current) setIsApplyingStudio(false);
    }
  };

  // Commit slider changes after a short debounce (keyboard arrow keys / pointer drag).
  const handleCommitStudioIntensity = (value) => {
    const intensity = Number(value);
    if (!studioResultUrl || studioActivePreset === 'reset') return;
    if (studioMeta?.intensity !== undefined && intensity === Number(studioMeta.intensity)) return;
    if (intensityTimerRef.current) clearTimeout(intensityTimerRef.current);
    intensityTimerRef.current = setTimeout(() => {
      handleApplyLightingPreset(studioActivePreset, intensity);
    }, 300);
  };

  // Restore/reset the lighting section whenever a different job is loaded or finishes.
  useEffect(() => {
    const jobId = currentJob?.job_id;
    studioReqSeq.current += 1;
    if (intensityTimerRef.current) clearTimeout(intensityTimerRef.current);
    setIsApplyingStudio(false);
    setStudioError('');
    setStudioMeta(null);
    setFinalImageVersion(0);
    if (!jobId) {
      setStudioActivePreset('natural');
      setStudioBaseUrl(null);
      setStudioResultUrl(null);
      return undefined;
    }
    let cancelled = false;
    (async () => {
      try {
        const resp = await axios.get(`/api/studio/relight/status/${encodeURIComponent(jobId)}`, { timeout: 10000 });
        if (cancelled) return;
        const applied = resp.data?.applied;
        const baseUrl = resp.data?.baseImageUrl;
        if (applied && applied.imageUrl) {
          const ts = Date.now();
          const base = applied.baseImageUrl || baseUrl;
          setStudioActivePreset(applied.presetName || 'natural');
          setStudioResultUrl(`${applied.imageUrl}?t=${ts}`);
          setStudioBaseUrl(base ? `${base}${base.includes('?') ? '&' : '?'}t=${ts}` : null);
          if (applied.intensity !== undefined && applied.presetName !== 'reset') {
            setStudioIntensity(Number(applied.intensity));
          }
          setStudioMeta({
            presetLabel: applied.presetLabel || applied.presetName,
            reusedMask: Boolean(applied.reusedCachedMask),
            maskSource: applied.maskSource || 'cached_birefnet_mask',
            bgPreserved: applied.original_background_preserved ?? false,
            bgMaxDiff: applied.background_max_pixel_diff ?? 0,
            bgMeanDiff: applied.background_mean_pixel_diff ?? 0,
            bgChanged: Boolean(applied.background_changed),
            bgPresetApplied: applied.background_lighting_applied ?? false,
            personColorsPreserved: applied.person_colors_preserved ?? true,
            fgChromaDiff: applied.meanFgChromaDiff ?? 0,
            intensity: applied.intensity ?? 100,
            engine: applied.engine || 'ic_light_sd15_fc',
            cached: Boolean(applied.cached),
            device: applied.device || 'cuda',
            timeSec: undefined,
            updatesFinalOutput: Boolean(applied.finalOutputUrl),
            fixedBgHex: resp.data?.fixedBackgroundHex || '#FFFFFF',
            resolution: applied.resolution || '-',
          });
          if (applied.presetName && applied.presetName !== 'reset') {
            setFinalImageVersion((v) => v + 1);
          }
        } else {
          setStudioResultUrl(null);
          setStudioBaseUrl(null);
          setStudioActivePreset('natural');
        }
      } catch {
        if (!cancelled) {
          setStudioResultUrl(null);
          setStudioBaseUrl(null);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentJob?.job_id, currentJob?.status]);

  const handleSelectHistoryJob = async (jobId) => {
    setUiError('');
    try {
      const resp = await axios.get(`/api/tryon/job/${encodeURIComponent(jobId)}`);
      setCurrentJob(resp.data);
      if (resp.data.status === 'running') {
        connectSse(jobId);
      }
    } catch (err) {
      setUiError(err.response?.data?.error || 'Could not load job details.');
    }
  };

  const executions = currentJob?.model_executions || createEmptyExecutions();

  const executionMap = useMemo(() => {
    const map = {};
    for (const row of executions) {
      map[row.model_name] = row;
    }
    return map;
  }, [executions]);

  const completedStagesCount = useMemo(
    () =>
      STAGE_META.filter((s) => {
        const status = executionMap[s.key]?.status;
        return status === 'completed' || status === 'skipped';
      }).length,
    [executionMap]
  );

  const progressPercent = Math.round((completedStagesCount / STAGE_META.length) * 100);

  const personDisplayUrl =
    toAssetUrl(currentJob?.person_image) || personLocalPreview;
  const clothingDisplayUrl =
    toAssetUrl(currentJob?.clothing_image) || clothingLocalPreview;

  const leffaTryonUrl =
    toAssetUrl(currentJob?.artifacts?.leffa) ||
    toAssetUrl(executionMap['Leffa']?.output_path);
  const realesrganUrl =
    toAssetUrl(currentJob?.artifacts?.realesrgan) ||
    toAssetUrl(executionMap['Real-ESRGAN']?.output_path);
  const gfpganUrl =
    toAssetUrl(currentJob?.artifacts?.gfpgan) ||
    toAssetUrl(executionMap['GFPGAN']?.output_path);
  const opencvFinalUrl =
    toAssetUrl(currentJob?.artifacts?.opencv_final) ||
    toAssetUrl(executionMap['Studio-Background']?.output_path) ||
    toAssetUrl(executionMap['OpenCV-Enhance']?.output_path);

  const finalResultBaseUrl =
    opencvFinalUrl || toAssetUrl(currentJob?.result?.result_path) || leffaTryonUrl;
  const finalResultUrl =
    finalResultBaseUrl && finalImageVersion > 0
      ? `${finalResultBaseUrl}${finalResultBaseUrl.includes('?') ? '&' : '?'}v=${finalImageVersion}`
      : finalResultBaseUrl;
  const studioBgRunning = (executionMap['Studio-Background']?.status || '').toLowerCase() === 'running';
  const qualityStages = currentJob?.quality_report?.stages || null;
  const gfpganStageStatus = (executionMap['GFPGAN']?.status || currentJob?.quality_report?.stages?.gfpgan?.status || '').toLowerCase();

  const sliderPair = useMemo(() => {
    if (compareMode === 'leffa_vs_esrgan' && leffaTryonUrl && realesrganUrl) {
      return { before: leffaTryonUrl, after: realesrganUrl, bLabel: 'Leffa (05)', aLabel: 'Real-ESRGAN (06)' };
    }
    if (compareMode === 'leffa_vs_final' && leffaTryonUrl && finalResultUrl) {
      return { before: leffaTryonUrl, after: finalResultUrl, bLabel: 'Original AI (05)', aLabel: 'Final Studio (09)' };
    }
    return { before: personDisplayUrl, after: finalResultUrl, bLabel: 'Original Person', aLabel: 'Final Try-On' };
  }, [compareMode, personDisplayUrl, leffaTryonUrl, realesrganUrl, finalResultUrl]);

  const pythonReady = health?.python?.status === 'ok';
  const isJobRunning = currentJob?.status === 'running';
  const leffaStatusLabel = isJobRunning
    ? 'Processing'
    : currentJob?.status === 'completed'
    ? 'Completed'
    : currentJob?.status === 'failed'
    ? 'Failed'
    : health?.python?.leffa_status?.status || 'Ready';

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>AI Virtual Try-On</h1>
          <p>Local AI Processing Dashboard</p>
        </div>
        <div className="header-meta">
          {currentJob?.job_id && (
            <span className="pill">Job: {currentJob.job_id}</span>
          )}
          <span className={`pill ${sseConnected ? 'pill-ok' : ''}`}>
            SSE: {sseConnected ? 'Connected' : 'Idle'}
          </span>
          <span className="pill">Model: Leffa</span>
          <span className={`pill ${leffaStatusLabel === 'Completed' ? 'pill-ok' : leffaStatusLabel === 'Failed' ? 'pill-warn' : ''}`}>
            Status: {leffaStatusLabel}
          </span>
          <span className={`pill ${pythonReady ? 'pill-ok' : 'pill-warn'}`}>
            AI Engine: {pythonReady ? `${health.python.device_name}` : 'Offline'}
          </span>
        </div>
      </header>

      <div className="dashboard-grid">
        {/* LEFT SECTION */}
        <section className="panel">
          <h2 className="panel-title">Input Images</h2>

          <div className="upload-box">
            <label htmlFor="person-upload">
              1. Upload Person Image(s) {personFiles.length > 1 ? `(${personFiles.length} selected)` : ''}
            </label>
            <input
              id="person-upload"
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => setPersonFiles(Array.from(e.target.files || []))}
            />
            <div className="preview-frame">
              {personLocalPreview ? (
                <img src={personLocalPreview} alt="Person preview" />
              ) : (
                <span>Select 1 or more person images</span>
              )}
            </div>
          </div>

          <div className="upload-box">
            <label htmlFor="clothing-upload">
              2. Upload Clothing Image(s) {clothingFiles.length > 1 ? `(${clothingFiles.length} selected)` : ''}
            </label>
            <input
              id="clothing-upload"
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => setClothingFiles(Array.from(e.target.files || []))}
            />
            <div className="preview-frame">
              {clothingLocalPreview ? (
                <img src={clothingLocalPreview} alt="Clothing preview" />
              ) : (
                <span>Select 1 or more clothing images</span>
              )}
            </div>
          </div>

          {batchPairCount > 1 && (
            <div className="stage-note" style={{ marginBottom: 10 }}>
              Batch ready: <strong>{batchPairCount} photos</strong> will be queued and processed sequentially (safe for 4 GB VRAM).
            </div>
          )}

          <div className="upload-box">
            <label htmlFor="category-select">3. Garment Category</label>
            <select
              id="category-select"
              className="ba-pair-select"
              value={garmentCategory}
              onChange={(e) => setGarmentCategory(e.target.value)}
            >
              <option value="auto">
                Auto Detect {detectedCategoryInfo ? `— ${detectedCategoryInfo.label}` : '(Recommended)'}
              </option>
              <option value="upper_body">Upper Body (VITON-HD)</option>
              <option value="lower_body">Lower Body (DressCode)</option>
              <option value="dresses">Dresses (DressCode)</option>
            </select>
            {isDetectingCategory && (
              <div style={{ marginTop: 6, fontSize: 11, color: '#2563eb', fontWeight: 600 }}>
                Detecting garment type...
              </div>
            )}
            {!isDetectingCategory && detectedCategoryInfo && garmentCategory === 'auto' && (
              <div style={{ marginTop: 6, fontSize: 11, color: '#059669', fontWeight: 600 }}>
                Auto-selected: {detectedCategoryInfo.label} ({Math.round((detectedCategoryInfo.confidence || 0.8) * 100)}%)
              </div>
            )}
          </div>

          <button
            className="btn btn-primary"
            onClick={handleStartProcessing}
            disabled={isSubmitting || personFiles.length === 0 || clothingFiles.length === 0}
          >
            {isSubmitting
              ? 'Queueing...'
              : isJobRunning
              ? 'Add Next Photo to Queue'
              : 'Generate Try-On'}
          </button>

          {queueItems.length > 0 && (
            <div className="upload-box" style={{ marginTop: 14 }}>
              <label>Batch Queue ({queueItems.length} active)</label>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {queueItems.map((item) => (
                  <div
                    key={item.job_id}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      padding: '6px 8px',
                      border: '1px solid #e2e8f0',
                      borderRadius: 6,
                      background: item.status === 'running' ? '#eff6ff' : '#f8fafc',
                      fontSize: 12,
                    }}
                  >
                    <button
                      type="button"
                      onClick={() => handleSelectHistoryJob(item.job_id)}
                      style={{
                        border: 'none',
                        background: 'transparent',
                        cursor: 'pointer',
                        padding: 0,
                        fontWeight: 600,
                        color: '#0f172a',
                      }}
                    >
                      {item.job_id} — {STATUS_LABELS[item.status] || item.status}
                      {item.status === 'queued' && prefetchInfo?.prefetchedJobIds?.includes(item.job_id) && (
                        <span style={{ marginLeft: 6, fontSize: 10, color: '#059669', fontWeight: 700 }}>
                          • CPU Ready
                        </span>
                      )}
                      {item.status === 'queued' && prefetchInfo?.status === 'running' && prefetchInfo?.jobId === item.job_id && (
                        <span style={{ marginLeft: 6, fontSize: 10, color: '#2563eb', fontWeight: 700 }}>
                          • CPU Prefetching
                        </span>
                      )}
                    </button>
                    {item.status === 'queued' && (
                      <button
                        type="button"
                        onClick={() => handleCancelQueued(item.job_id)}
                        style={{
                          border: 'none',
                          background: 'transparent',
                          color: '#dc2626',
                          cursor: 'pointer',
                          fontSize: 11,
                          fontWeight: 600,
                        }}
                      >
                        Cancel
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {currentJob?.status === 'failed' && (
            <button
              className="btn btn-secondary"
              style={{ width: '100%', marginTop: 10 }}
              onClick={handleRetry}
              disabled={isSubmitting}
            >
              Retry Failed Job
            </button>
          )}

          {uiError && <div className="error-banner">{uiError}</div>}
        </section>

        {/* CENTER SECTION */}
        <section className="panel">
          <h2 className="panel-title">
            <span>Sequential AI Pipeline</span>
            <span className="pill">
              {completedStagesCount} / {STAGE_META.length} Stages
            </span>
          </h2>

          <div className="progress-wrapper">
            <div className="progress-header">
              <span>Pipeline Progress</span>
              <span>{progressPercent}%</span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${progressPercent}%` }}
              />
            </div>
          </div>

          <div className="stage-list">
            {STAGE_META.map((stage) => {
              const exec = executionMap[stage.key] || {
                status: 'waiting',
              };
              const status = (exec.status || 'waiting').toLowerCase();
              const previewUrl = toAssetUrl(exec.output_path);

              return (
                <div
                  key={stage.key}
                  className={`stage-card is-${status}`}
                >
                  <div className="stage-top">
                    <span className="stage-name">{stage.title}</span>
                    <span className={`status-badge status-${status}`}>
                      {STATUS_LABELS[status] || status}
                    </span>
                  </div>

                  <div className="stage-meta">
                    <div>
                      <span>Start Time</span>
                      <strong>{formatTime(exec.started_at)}</strong>
                    </div>
                    <div>
                      <span>Completed</span>
                      <strong>{formatTime(exec.completed_at)}</strong>
                    </div>
                    <div>
                      <span>Duration</span>
                      <strong>
                        {exec.duration != null ? `${exec.duration}s` : '—'}
                      </strong>
                    </div>
                  </div>

                  {previewUrl && !previewUrl.toLowerCase().endsWith('.json') && !previewUrl.toLowerCase().endsWith('.glb') && (
                    <div className="stage-preview">
                      <img src={previewUrl} alt={`${stage.key} output`} />
                    </div>
                  )}

                  {exec.error_message && (
                    <div className={status === 'skipped' ? 'stage-note' : 'stage-error'}>
                      {exec.error_message}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* RIGHT SECTION */}
        <section className="panel">
          <h2 className="panel-title">Output Preview</h2>

          <div className="mini-inputs">
            <div className="mini-card">
              <span>Original Person</span>
              {personDisplayUrl ? (
                <img src={personDisplayUrl} alt="Original person" />
              ) : (
                <div style={{ height: 120, lineHeight: '120px', fontSize: 12, color: '#64748b' }}>
                  Waiting
                </div>
              )}
            </div>
            <div className="mini-card">
              <span>Selected Clothing</span>
              {clothingDisplayUrl ? (
                <img src={clothingDisplayUrl} alt="Selected clothing" />
              ) : (
                <div style={{ height: 120, lineHeight: '120px', fontSize: 12, color: '#64748b' }}>
                  Waiting
                </div>
              )}
            </div>
          </div>

          <div className="final-result-box">
            <h3>
              {showCompare ? 'Before & After Slider' : 'Final High-Quality Try-On'}
            </h3>

            {studioBgRunning && (
              <div className="studio-bg-loading" role="status" aria-live="polite">
                <span className="studio-spinner" aria-hidden="true" />
                <div>
                  <strong>Processing Studio Background…</strong>
                  <span>Removing the original background and compositing onto the white curved infinity studio.</span>
                </div>
              </div>
            )}

            {showCompare && sliderPair.before && sliderPair.after ? (
              <div>
                <div className="ba-controls">
                  <select
                    className="ba-pair-select"
                    value={compareMode}
                    onChange={(e) => setCompareMode(e.target.value)}
                  >
                    <option value="person_vs_final">Original Person vs Final Result</option>
                    {leffaTryonUrl && finalResultUrl && (
                      <option value="leffa_vs_final">Leffa (05) vs Final Studio (09)</option>
                    )}
                    {leffaTryonUrl && realesrganUrl && (
                      <option value="leffa_vs_esrgan">Leffa (05) vs Real-ESRGAN (06)</option>
                    )}
                  </select>
                </div>
                <BeforeAfterSlider
                  beforeUrl={sliderPair.before}
                  afterUrl={sliderPair.after}
                  beforeLabel={sliderPair.bLabel}
                  afterLabel={sliderPair.aLabel}
                />
              </div>
            ) : (
              <div className="final-image-wrap">
                {finalResultUrl ? (
                  <img src={finalResultUrl} alt="Final enhanced virtual try-on" />
                ) : (
                  <span>Final enhanced output will appear after pipeline completes</span>
                )}
              </div>
            )}

            <div className="actions-row">
              <button
                className="btn btn-secondary"
                style={{ width: '100%' }}
                disabled={!finalResultUrl || !personDisplayUrl}
                onClick={() => setShowCompare((v) => !v)}
              >
                {showCompare ? 'Single View' : 'Before / After Slider'}
              </button>
            </div>

            <div className="download-stack">
              <a
                className="btn btn-secondary"
                style={{
                  textDecoration: 'none',
                  pointerEvents: leffaTryonUrl ? 'auto' : 'none',
                  opacity: leffaTryonUrl ? 1 : 0.5,
                }}
                href={
                  currentJob?.job_id && leffaTryonUrl
                    ? `/api/tryon/download/${encodeURIComponent(currentJob.job_id)}?stage=leffa`
                    : '#'
                }
              >
                Download Original AI Result (05)
              </a>
              <a
                className="btn btn-secondary"
                style={{
                  textDecoration: 'none',
                  pointerEvents: realesrganUrl ? 'auto' : 'none',
                  opacity: realesrganUrl ? 1 : 0.5,
                }}
                href={
                  currentJob?.job_id && realesrganUrl
                    ? `/api/tryon/download/${encodeURIComponent(currentJob.job_id)}?stage=realesrgan`
                    : '#'
                }
              >
                Download Real-ESRGAN Enhanced (06)
              </a>
              <a
                className="btn btn-primary"
                style={{
                  textDecoration: 'none',
                  pointerEvents: finalResultUrl ? 'auto' : 'none',
                  opacity: finalResultUrl ? 1 : 0.5,
                }}
                href={
                  currentJob?.job_id && finalResultUrl
                    ? `/api/tryon/download/${encodeURIComponent(currentJob.job_id)}?stage=final`
                    : '#'
                }
              >
                Download Final High-Quality Result (09 Studio)
              </a>
            </div>
          </div>

          <button
            className="btn btn-secondary inspector-toggle"
            onClick={() => setInspectorOpen((v) => !v)}
          >
            {inspectorOpen
              ? 'Hide Intermediate Outputs'
              : 'Inspect Intermediate Outputs'}
          </button>

          {inspectorOpen && (
            <div className="inspector-grid">
              {STAGE_META.map((stage) => {
                const exec = executionMap[stage.key];
                const url = toAssetUrl(exec?.output_path);
                return (
                  <div key={stage.key} className="inspector-item">
                    <h4>{stage.title}</h4>
                    {url ? (
                      <img src={url} alt={`${stage.key} intermediate`} />
                    ) : (
                      <span style={{ fontSize: 12, color: '#64748b' }}>
                        No output generated yet
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* IMAGE QUALITY COMPARISON GALLERY & METRICS */}
      {currentJob && (
        <section className="panel comparison-section">
          <h2 className="panel-title">
            <span>Image Quality Comparison Pipeline</span>
            <span className="pill">Original → Leffa → Real-ESRGAN → GFPGAN → OpenCV → Studio</span>
          </h2>

          <div className="comparison-cards-6">
            <div className="compare-card">
              <h4>1. Original Person</h4>
              <div className="compare-card-img">
                {personDisplayUrl ? <img src={personDisplayUrl} alt="Original person" /> : 'Pending'}
              </div>
            </div>
            <div className="compare-card">
              <h4>2. Original Clothing</h4>
              <div className="compare-card-img">
                {clothingDisplayUrl ? <img src={clothingDisplayUrl} alt="Original clothing" /> : 'Pending'}
              </div>
            </div>
            <div className="compare-card">
              <h4>3. Leffa (05)</h4>
              <div className="compare-card-img">
                {leffaTryonUrl ? <img src={leffaTryonUrl} alt="Leffa output" /> : 'Waiting'}
              </div>
            </div>
            <div className="compare-card">
              <h4>4. Real-ESRGAN (06)</h4>
              <div className="compare-card-img">
                {realesrganUrl ? <img src={realesrganUrl} alt="Real-ESRGAN output" /> : 'Waiting'}
              </div>
            </div>
            <div className="compare-card">
              <h4>5. GFPGAN Face (07)</h4>
              <div className="compare-card-img">
                {gfpganUrl ? (
                  <img src={gfpganUrl} alt="GFPGAN output" />
                ) : gfpganStageStatus === 'skipped' ? (
                  <span>Skipped — Face already sharp & faithful to original</span>
                ) : (
                  'Conditional (Pending)'
                )}
              </div>
            </div>
            <div className="compare-card">
              <h4>6. Final Output (09 Studio)</h4>
              <div className="compare-card-img">
                {opencvFinalUrl ? <img src={opencvFinalUrl} alt="Final enhanced output" /> : 'Waiting'}
              </div>
            </div>
          </div>

          {qualityStages && (
            <div style={{ marginTop: 18, overflowX: 'auto' }}>
              <table className="history-table">
                <thead>
                  <tr>
                    <th>Stage</th>
                    <th>Status</th>
                    <th>Model Used</th>
                    <th>Resolution</th>
                    <th>File Size</th>
                    <th>Sharpness (Laplacian Var)</th>
                    <th>BRISQUE Score</th>
                    <th>Time</th>
                    <th>Peak VRAM</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(qualityStages).map(([k, s]) => (
                    <tr key={k}>
                      <td><strong>{s.label || k}</strong></td>
                      <td>
                        <span className={`status-badge status-${(s.status || 'waiting').toLowerCase() === 'success' ? 'completed' : (s.status || 'waiting').toLowerCase()}`}>
                          {s.status}
                        </span>
                      </td>
                      <td>{s.model_used || '—'}</td>
                      <td>{s.resolution || '—'}</td>
                      <td>{s.file_size_kb != null ? `${s.file_size_kb} KB` : '—'}</td>
                      <td>{s.laplacian_variance != null ? s.laplacian_variance : '—'}</td>
                      <td>{s.brisque_score != null ? s.brisque_score : 'N/A'}</td>
                      <td>{s.processing_time_s != null ? `${s.processing_time_s}s` : '—'}</td>
                      <td>{s.peak_gpu_memory_mb != null ? `${s.peak_gpu_memory_mb} MB` : 'N/A (CPU)'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {(currentJob.quality_report?.notes || []).length > 0 && (
                <div className="metrics-note">
                  {currentJob.quality_report.notes.map((n, idx) => (
                    <div key={idx}>• {n}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* AI STUDIO — FIXED LIGHT GREY BACKGROUND + ONE-CLICK LIGHTING PRESETS */}
      <section className="panel history-section">
        <div className="panel-title" style={{ flexWrap: 'wrap', gap: 12 }}>
          <span>AI Studio — Auto Background Replacement + IC-Light Lighting Effects</span>
          <span
            className="pill"
            style={{ background: '#f8fafc', color: '#0f172a', border: '1px solid #cbd5e1', fontWeight: 700 }}
          >
            Background: White Curved Infinity Studio (auto in Stage 9 · presets light the backdrop)
          </span>
        </div>

        {/* Before / After Image Preview */}
        {studioResultUrl ? (
          <div style={{ display: 'grid', gridTemplateColumns: studioBaseUrl ? 'repeat(auto-fit, minmax(240px, 1fr))' : 'minmax(240px, 420px)', gap: 14, marginBottom: 14 }}>
            {studioBaseUrl && (
              <div style={{ borderRadius: 12, overflow: 'hidden', border: '1px solid rgba(148,163,184,0.22)', background: '#E8E8E8' }}>
                <div style={{ padding: '7px 12px', fontSize: 11, fontWeight: 700, color: '#cbd5e1', borderBottom: '1px solid rgba(148,163,184,0.2)', background: '#0f172a' }}>
                  Before (Original White Studio — unchanged person)
                </div>
                <img src={studioBaseUrl} alt="Before lighting preset" style={{ width: '100%', display: 'block' }} />
              </div>
            )}
            <div style={{ borderRadius: 12, overflow: 'hidden', border: '2px solid #6366f1', background: '#E8E8E8' }}>
              <div style={{ padding: '7px 12px', fontSize: 11, fontWeight: 700, color: '#c7d2fe', borderBottom: '1px solid rgba(99,102,241,0.35)', background: '#1e1b4b' }}>
                After ({studioMeta?.presetLabel || studioActivePreset} — backdrop lit, person colours kept)
              </div>
              <img src={studioResultUrl} alt="Studio lighting result" style={{ width: '100%', display: 'block' }} />
            </div>
          </div>
        ) : (
          <p style={{ margin: '0 0 12px', fontSize: 12, color: '#94a3b8' }}>
            {currentJob?.job_id
              ? 'Stage 9 already replaced the background with the white curved infinity studio. Each lighting preset now changes ONLY the studio backdrop lighting (golden, cool, bright, cinematic, rim halo, etc.) — the person stays untouched: face, skin tone, garment colours and details are fully preserved. First run of a preset takes ~60–90s on GPU (4GB); changing intensity afterwards is instant.'
              : 'Run or load a completed try-on job first to use auto background replacement and one-click studio lighting presets.'}
          </p>
        )}

        {/* Lighting Intensity Slider (0-100%) — lights the studio backdrop per preset, person colours kept */}
        <div style={{ marginBottom: 14, padding: '10px 14px', borderRadius: 10, background: '#0f172a', border: '1px solid rgba(148,163,184,0.2)', display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
          <label style={{ fontSize: 12, fontWeight: 700, color: '#e2e8f0', minWidth: 180 }}>
            Lighting Intensity: {studioIntensity}%
          </label>
          <input
            type="range"
            min="0"
            max="100"
            value={studioIntensity}
            onChange={(e) => {
              const next = Number(e.target.value);
              setStudioIntensity(next);
              handleCommitStudioIntensity(next);
            }}
            aria-label="Lighting intensity percentage"
            style={{ flex: 1, minWidth: 180, accentColor: '#6366f1' }}
          />
          {studioMeta?.bgChanged && (
            <span className="pill pill-ok" style={{ fontSize: 11 }}>
              Backdrop relit (Δ {studioMeta.bgMeanDiff ?? 0}) · Person colours preserved
            </span>
          )}
          {studioMeta && !studioMeta.bgChanged && studioMeta.bgPresetApplied === false && studioActivePreset !== 'reset' && (
            <span className="pill" style={{ fontSize: 11 }}>
              Person colours preserved
            </span>
          )}
        </div>

        {/* 7 One-Click Studio Lighting Preset Buttons */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 10, marginBottom: 14 }}>
          {[
            ['natural', 'Natural Light'],
            ['softbox', 'Softbox Light'],
            ['bright', 'Bright Studio'],
            ['cinematic', 'Cinematic Light'],
            ['warm', 'Warm Golden Light'],
            ['cool', 'Cool Light'],
            ['rim', 'Rim Light'],
          ].map(([id, label]) => {
            const isActive = studioActivePreset === id && Boolean(studioResultUrl);
            return (
              <button
                key={id}
                type="button"
                disabled={isApplyingStudio || !currentJob?.job_id}
                onClick={() => handleApplyLightingPreset(id)}
                style={{
                  padding: '10px 12px',
                  borderRadius: 10,
                  border: isActive ? '2px solid #818cf8' : '1px solid rgba(148,163,184,0.24)',
                  background: isActive ? 'linear-gradient(135deg,#6366f1,#8b5cf6)' : '#161f33',
                  color: isActive ? '#ffffff' : '#e2e8f0',
                  fontWeight: 700,
                  fontSize: 13,
                  boxShadow: isActive ? '0 6px 18px rgba(99,102,241,0.4)' : 'none',
                  cursor: isApplyingStudio || !currentJob?.job_id ? 'not-allowed' : 'pointer',
                  opacity: isApplyingStudio || !currentJob?.job_id ? 0.55 : 1,
                }}
              >
                {isApplyingStudio && studioActivePreset === id ? 'Applying...' : label}
              </button>
            );
          })}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'center' }}>
          <button
            type="button"
            className="btn btn-secondary"
            style={{ width: 'auto', padding: '9px 18px', fontSize: 13 }}
            disabled={isApplyingStudio || !currentJob?.job_id}
            onClick={() => handleApplyLightingPreset('reset')}
          >
            Reset Lighting
          </button>
          <a
            className="btn btn-primary"
            style={{ width: 'auto', textDecoration: 'none', padding: '9px 20px', fontSize: 13, pointerEvents: studioResultUrl ? 'auto' : 'none', opacity: studioResultUrl ? 1 : 0.45 }}
            href={
              currentJob?.job_id && studioResultUrl
                ? `/api/tryon/download/${encodeURIComponent(currentJob.job_id)}?stage=studio`
                : '#'
            }
          >
            Download Final Image
          </a>
          {isApplyingStudio && (
            <span style={{ fontSize: 12, fontWeight: 600, color: '#a5b4fc' }}>
              Applying {studioActivePreset} lighting (IC-Light luminance-only on person + preset backdrop lighting — first run ~60–90s, no Leffa/BiRefNet re-run)...
            </span>
          )}
          {studioMeta && !isApplyingStudio && (
            <span style={{ fontSize: 11, color: '#94a3b8' }}>
              Preset: <strong style={{ color: '#e2e8f0' }}>{studioMeta.presetLabel}</strong> · Person colours: <strong style={{ color: '#e2e8f0' }}>{studioMeta.personColorsPreserved ? `preserved (chroma Δ ${studioMeta.fgChromaDiff ?? 0})` : 'changed'}</strong> · Backdrop: <strong style={{ color: '#e2e8f0' }}>{studioMeta.bgChanged ? `relit (Δ ${studioMeta.bgMeanDiff ?? 0})` : 'white studio'}</strong> · Mask: <strong style={{ color: '#e2e8f0' }}>{studioMeta.reusedMask ? 'Cached BiRefNet' : studioMeta.maskSource}</strong> · {studioMeta.resolution} · {studioMeta.timeSec}s
            </span>
          )}
        </div>

        {studioError && (
          <div style={{ marginTop: 12, padding: '8px 12px', borderRadius: 8, background: 'rgba(244,63,94,0.14)', color: '#fecdd3', fontSize: 12, border: '1px solid rgba(251,113,133,0.35)' }}>
            {studioError}
          </div>
        )}
      </section>

      {/* HIGH-PERFORMANCE BACKGROUND RELIGHTING (FAST OPENCV + OPTIONAL IC-LIGHT) */}
      <Suspense fallback={null}>
        <BackgroundRelightPanel jobId={currentJob?.job_id || null} onToast={pushToast} />
      </Suspense>

      {/* SAVED OUTPUTS GALLERY (OLD + NEW TRY-ONS WITH BEFORE/AFTER SLIDER) */}
      <section className="panel history-section">
        <div className="panel-title" style={{ flexWrap: 'nowrap', gap: 12 }}>
          <span style={{ whiteSpace: 'nowrap' }}>
            Saved Try-On Outputs ({history.filter((j) => j.status === 'completed' && j.result_path).length})
          </span>
          <button
            type="button"
            className={showSavedOutputs ? 'btn btn-secondary' : 'btn btn-primary'}
            style={{ width: 'auto', whiteSpace: 'nowrap', padding: '8px 18px', fontSize: '0.86rem' }}
            onClick={() => {
              if (!showSavedOutputs) fetchHistory();
              setShowSavedOutputs((v) => !v);
            }}
          >
            {showSavedOutputs ? 'Hide Output' : 'Show Output'}
          </button>
        </div>

        {showSavedOutputs && (() => {
          const completedJobs = history.filter((j) => j.status === 'completed' && j.result_path);
          if (completedJobs.length === 0) {
            return (
              <p style={{ margin: 0, color: '#64748b', fontSize: '0.9rem' }}>
                No completed try-on outputs saved yet.
              </p>
            );
          }
          return (
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))',
                gap: 18,
                marginTop: 12,
              }}
            >
              {completedJobs.map((item) => {
                const beforeUrl = toAssetUrl(item.person_image);
                const afterUrl = toAssetUrl(item.result_path);
                const clothUrl = toAssetUrl(item.clothing_image);
                return (
                  <div
                    key={item.job_id}
                    style={{
                      border: '1px solid #e2e8f0',
                      borderRadius: 12,
                      padding: 12,
                      background: '#f8fafc',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 10,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                      <div>
                        <strong style={{ fontSize: '0.95rem', color: '#0f172a' }}>{item.job_id}</strong>
                        <div style={{ fontSize: 11, color: '#64748b' }}>
                          {formatTime(item.completed_at || item.created_at)}
                        </div>
                      </div>
                      {clothUrl && (
                        <img
                          src={clothUrl}
                          alt="Garment"
                          style={{
                            width: 38,
                            height: 38,
                            objectFit: 'cover',
                            borderRadius: 6,
                            border: '1px solid #cbd5e1',
                            background: '#fff',
                          }}
                        />
                      )}
                    </div>

                    {beforeUrl && afterUrl ? (
                      <BeforeAfterSlider
                        beforeUrl={beforeUrl}
                        afterUrl={afterUrl}
                        beforeLabel="Before"
                        afterLabel="After"
                      />
                    ) : afterUrl ? (
                      <img
                        src={afterUrl}
                        alt={`${item.job_id} output`}
                        style={{ width: '100%', borderRadius: 8, objectFit: 'contain' }}
                      />
                    ) : null}

                    <div style={{ display: 'flex', gap: 8 }}>
                      <a
                        className="btn btn-primary"
                        style={{ flex: 1, textAlign: 'center', textDecoration: 'none', padding: '7px 10px', fontSize: 12 }}
                        href={`/api/tryon/download/${encodeURIComponent(item.job_id)}?stage=final`}
                      >
                        Download
                      </a>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ flex: 1, padding: '7px 10px', fontSize: 12 }}
                        onClick={() => {
                          handleSelectHistoryJob(item.job_id);
                          window.scrollTo({ top: 0, behavior: 'smooth' });
                        }}
                      >
                        View Details
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          );
        })()}
      </section>

      {/* HISTORY TABLE */}
      <section className="panel history-section">
        <h2 className="panel-title">Recent Jobs (SQLite History)</h2>
        {history.length === 0 ? (
          <p style={{ margin: 0, color: '#64748b', fontSize: '0.9rem' }}>
            No jobs recorded yet.
          </p>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="history-table">
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Status</th>
                  <th>Created</th>
                  <th>Completed</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {history.map((item) => (
                  <tr key={item.job_id}>
                    <td>{item.job_id}</td>
                    <td>
                      <span className={`status-badge status-${item.status}`}>
                        {item.status}
                      </span>
                    </td>
                    <td>{formatTime(item.created_at)}</td>
                    <td>{formatTime(item.completed_at)}</td>
                    <td style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
                      <button
                        className="link-btn"
                        onClick={() => handleSelectHistoryJob(item.job_id)}
                      >
                        Load Job
                      </button>
                      <button
                        className="link-btn"
                        style={{ color: '#fb7185' }}
                        onClick={() => handleDeleteHistoryJob(item.job_id)}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {historyPagination.totalPages > 1 && (
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 12, fontSize: 12, color: '#94a3b8' }}>
                <span>
                  Page {historyPagination.page} of {historyPagination.totalPages} ({historyPagination.total} jobs)
                </span>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ width: 'auto', padding: '5px 12px', fontSize: 12 }}
                    disabled={!historyPagination.hasPrev}
                    onClick={() => fetchHistory(historyPagination.page - 1)}
                  >
                    Prev
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ width: 'auto', padding: '5px 12px', fontSize: 12 }}
                    disabled={!historyPagination.hasNext}
                    onClick={() => fetchHistory(historyPagination.page + 1)}
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </section>
      <Suspense fallback={null}>
        <ToastContainer toasts={toasts} onDismiss={dismissToast} />
      </Suspense>
    </div>
  );
}
