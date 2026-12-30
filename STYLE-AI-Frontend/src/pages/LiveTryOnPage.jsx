import { useEffect, useRef, useState } from 'react';
import { TRYON_GARMENTS } from '../data/garmentCatalog';
import {
  detectGarmentCategory,
  uploadTryOnImages,
  startTryOnJob,
  getJobStatus,
  applyRelightPreset,
  resetRelight,
  subscribeToJobEvents,
  getDownloadUrl,
} from '../services/tryonApiService';

const ACTIVE_JOB_KEY = 'styleai_active_tryon';
const SAVED_LOOKS_KEY = 'styleai_saved_looks';

const ALLOWED_TYPES = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp']);
const MAX_BYTES = 15 * 1024 * 1024;
const LIGHTING_PRESETS = [
  ['natural', 'Natural Light'],
  ['softbox', 'Softbox Light'],
  ['bright', 'Bright Studio'],
  ['cinematic', 'Cinematic Light'],
  ['warm', 'Warm Golden Light'],
  ['cool', 'Cool Light'],
  ['rim', 'Rim Light'],
];

function toUrl(rel) {
  if (!rel) return null;
  return rel.startsWith('/') || rel.startsWith('http') ? rel : `/${rel}`;
}

export default function LiveTryOnPage() {
  const [step, setStep] = useState('photo'); // 'photo' -> 'clothes'
  const [personFile, setPersonFile] = useState(null);
  const [personPreview, setPersonPreview] = useState(null);
  const [clothingFile, setClothingFile] = useState(null);
  const [clothingPreview, setClothingPreview] = useState(null);
  const [selectedCatalogId, setSelectedCatalogId] = useState(null);
  const [category, setCategory] = useState('auto');
  const [detected, setDetected] = useState(null);
  const [job, setJob] = useState(null);
  const [busy, setBusy] = useState(false);
  const [relightBusy, setRelightBusy] = useState(false);
  const [relightUrl, setRelightUrl] = useState(null);
  const [intensity, setIntensity] = useState(80);
  const [message, setMessage] = useState(null);
  const [savedLooks, setSavedLooks] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(SAVED_LOOKS_KEY) || '[]');
    } catch {
      return [];
    }
  });
  const [showSavedPanel, setShowSavedPanel] = useState(false);
  const unsubRef = useRef(null);

  const handleSaveLook = () => {
    const imgToSave = relightUrl || toUrl(job?.result?.result_path);
    if (!imgToSave || !job?.job_id) return;
    const outfitName =
      TRYON_GARMENTS.find((g) => g.id === selectedCatalogId)?.name ||
      detected?.label ||
      'Custom Outfit';
    const nextEntry = {
      id: `${job.job_id}-${Date.now()}`,
      jobId: job.job_id,
      imageUrl: imgToSave,
      outfitName,
      category,
      savedAt: new Date().toLocaleString(),
    };
    const alreadySaved = savedLooks.some((item) => item.jobId === job.job_id && item.imageUrl === imgToSave);
    if (alreadySaved) {
      setMessage({ type: 'info', text: 'This look is already saved.' });
      return;
    }
    const updated = [nextEntry, ...savedLooks].slice(0, 50);
    setSavedLooks(updated);
    try {
      localStorage.setItem(SAVED_LOOKS_KEY, JSON.stringify(updated));
    } catch {}
    setMessage({ type: 'success', text: 'Look saved! Click "View Saved Looks" to see it.' });
  };

  const handleRemoveSavedLook = (id) => {
    const updated = savedLooks.filter((item) => item.id !== id);
    setSavedLooks(updated);
    try {
      localStorage.setItem(SAVED_LOOKS_KEY, JSON.stringify(updated));
    } catch {}
  };

  useEffect(() => {
    // Restore active or completed try-on progress seamlessly across page navigation / refresh
    try {
      const raw = localStorage.getItem(ACTIVE_JOB_KEY);
      if (raw) {
        const saved = JSON.parse(raw);
        if (saved?.jobId) {
          setStep('clothes');
          if (saved.selectedCatalogId) setSelectedCatalogId(saved.selectedCatalogId);
          if (saved.category) setCategory(saved.category);
          if (typeof saved.intensity === 'number') setIntensity(saved.intensity);
          if (saved.relightUrl) setRelightUrl(saved.relightUrl);
          getJobStatus(saved.jobId)
            .then((data) => {
              setJob(data);
              if (data.status === 'running' || data.status === 'queued') {
                attachSse(saved.jobId);
              }
            })
            .catch(() => {
              localStorage.removeItem(ACTIVE_JOB_KEY);
            });
        }
      }
    } catch {
      // Ignore corrupt storage
    }
    return () => unsubRef.current?.();
  }, []);

  const persistActiveState = (patch) => {
    try {
      const prev = JSON.parse(localStorage.getItem(ACTIVE_JOB_KEY) || '{}');
      localStorage.setItem(ACTIVE_JOB_KEY, JSON.stringify({ ...prev, ...patch }));
    } catch {}
  };

  useEffect(() => {
    if (!personFile) {
      setPersonPreview(null);
      return undefined;
    }
    const url = URL.createObjectURL(personFile);
    setPersonPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [personFile]);

  useEffect(() => {
    if (!clothingFile) {
      setClothingPreview(null);
      return undefined;
    }
    const url = URL.createObjectURL(clothingFile);
    setClothingPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [clothingFile]);

  const validateFile = (f) => {
    if (!f) return 'No file selected.';
    if (!ALLOWED_TYPES.has(f.type.toLowerCase())) return 'Only JPG, PNG, or WebP images are allowed.';
    if (f.size > MAX_BYTES) return 'Image exceeds 15 MB limit.';
    return null;
  };

  const handlePersonSelected = (file) => {
    const err = validateFile(file);
    if (err) {
      setMessage({ type: 'error', text: err });
      return;
    }
    setPersonFile(file);
    setMessage(null);
    // Automatically shift to the clothes side after photo upload
    setStep('clothes');
  };

  const handleClothingChange = async (file) => {
    const err = validateFile(file);
    if (err) {
      setMessage({ type: 'error', text: err });
      return;
    }
    setSelectedCatalogId(null);
    setClothingFile(file);
    setMessage(null);
    try {
      const det = await detectGarmentCategory(file);
      setDetected(det);
    } catch {
      setDetected(null);
    }
  };

  const handleSelectCatalogGarment = async (g) => {
    setSelectedCatalogId(g.id);
    setMessage(null);
    try {
      const res = await fetch(g.image);
      const blob = await res.blob();
      const file = new File([blob], `${g.id}.jpg`, { type: blob.type || 'image/jpeg' });
      setClothingFile(file);
      const cat = /pant|trouser|jean/i.test(g.category || g.name)
        ? 'lower_body'
        : /dress|gown/i.test(g.category || g.name)
        ? 'dresses'
        : 'upper_body';
      setCategory(cat);
      setDetected({ category: cat, label: g.name });
    } catch {
      setMessage({ type: 'error', text: 'Could not load selected outfit image. You can upload one directly.' });
    }
  };

  const attachSse = (jobId) => {
    unsubRef.current?.();
    unsubRef.current = subscribeToJobEvents(jobId, {
      onSnapshot: (snap) => setJob(snap),
      onStageUpdate: (upd) => { if (upd.job) setJob(upd.job); },
      onCompleted: (done) => {
        setJob(done);
        setRelightUrl(null);
        setMessage({ type: 'success', text: 'Your look is ready!' });
      },
      onFailed: (fail) => {
        setJob(fail);
        setMessage({ type: 'error', text: 'Something went wrong while creating your look. Please try again.' });
      },
    });
  };

  const handleRunTryOn = async () => {
    if (!personFile || !clothingFile) {
      setMessage({ type: 'error', text: 'Please upload your photo and select an outfit first.' });
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const up = await uploadTryOnImages(personFile, clothingFile);
      const started = await startTryOnJob({
        personImagePath: up.personImagePath,
        clothingImagePath: up.clothingImagePath,
        garmentCategory: category === 'auto' && detected?.category ? detected.category : category,
      });
      setJob(started.job);
      setRelightUrl(null);
      persistActiveState({
        jobId: started.jobId,
        selectedCatalogId,
        category: category === 'auto' && detected?.category ? detected.category : category,
        intensity,
        relightUrl: null,
      });
      attachSse(started.jobId);
    } catch (err) {
      setMessage({ type: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  };

  const handleRelight = async (preset) => {
    if (!job?.job_id) return;
    setRelightBusy(true);
    try {
      const resp =
        preset === 'reset'
          ? await resetRelight(job.job_id)
          : await applyRelightPreset({ jobId: job.job_id, lighting_preset: preset, intensity });
      const imgUrl = resp.relighted_image || resp.imageUrl;
      if (imgUrl) {
        const busted = `${imgUrl}?t=${Date.now()}`;
        setRelightUrl(busted);
        persistActiveState({ relightUrl: busted, intensity });
      }
    } catch (err) {
      setMessage({ type: 'error', text: err.message });
    } finally {
      setRelightBusy(false);
    }
  };

  const resultUrl = relightUrl || toUrl(job?.result?.result_path);
  const stages = job?.model_executions || [];
  const isProcessing = busy || job?.status === 'running' || job?.status === 'queued';
  const doneCount = stages.filter((s) => s.status === 'completed' || s.status === 'skipped').length;
  const activeStage = stages.find((s) => s.status === 'running') || null;
  const STAGE_LABELS = {
    YOLOv8: 'Detecting your photo...',
    DWPose: 'Aligning your posture...',
    SCHP: 'Measuring outfit area...',
    DensePose: 'Mapping body contours...',
    Leffa: 'Fitting your outfit...',
    'Real-ESRGAN': 'Enhancing sharpness...',
    GFPGAN: 'Refining portrait details...',
    'OpenCV-Enhance': 'Balancing colors...',
    'Studio-Background': 'Placing in studio...',
  };
  const totalStages = stages.length || 9;
  const basePct = Math.round((doneCount / totalStages) * 100);
  const progressPct =
    job?.status === 'completed'
      ? 100
      : Math.min(97, basePct + (activeStage ? Math.round(50 / totalStages) : 0));
  const friendlyStep = activeStage
    ? STAGE_LABELS[activeStage.model_name] || 'Creating your look...'
    : doneCount === 0
    ? 'Preparing your photo...'
    : 'Finalizing your look...';

  // Safety sync: keep progress live even if SSE reconnects behind proxy
  useEffect(() => {
    if (!job?.job_id || (job.status !== 'running' && job.status !== 'queued')) return undefined;
    const t = setInterval(() => {
      getJobStatus(job.job_id)
        .then((data) => {
          if (data) setJob(data);
        })
        .catch(() => {});
    }, 4000);
    return () => clearInterval(t);
  }, [job?.job_id, job?.status]);

  return (
    <div style={{ maxWidth: 1240, margin: '0 auto', padding: '100px 24px 60px', color: '#f1f5f9' }}>
      <div style={{ marginBottom: 24, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: '2rem', fontWeight: 700 }}>Virtual Try-On Studio</h1>
          <p style={{ margin: '6px 0 0', opacity: 0.72, fontSize: 14 }}>
            {step === 'photo'
              ? 'Step 1: Upload your photo to continue to outfits.'
              : 'Step 2: Choose an outfit and click Try On.'}
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowSavedPanel((v) => !v)}
          style={{
            padding: '10px 18px',
            borderRadius: 10,
            border: '1px solid rgba(212,175,55,0.65)',
            background: showSavedPanel ? 'rgba(212,175,55,0.2)' : 'rgba(255,255,255,0.04)',
            color: '#f5e6a3',
            fontWeight: 700,
            fontSize: 13,
            cursor: 'pointer',
          }}
        >
          {showSavedPanel ? 'Hide Saved Looks' : `View Saved Looks (${savedLooks.length})`}
        </button>
      </div>

      {showSavedPanel && (
        <div style={{ marginBottom: 24, padding: 20, borderRadius: 14, border: '1px solid rgba(212,175,55,0.35)', background: 'rgba(255,255,255,0.03)' }}>
          <h3 style={{ marginTop: 0 }}>Saved Looks ({savedLooks.length})</h3>
          {savedLooks.length === 0 ? (
            <p style={{ margin: 0, opacity: 0.7, fontSize: 13 }}>No saved looks yet. Generate a try-on and click Save Look.</p>
          ) : (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(210px, 1fr))', gap: 14 }}>
              {savedLooks.map((item) => (
                <div key={item.id} style={{ borderRadius: 12, overflow: 'hidden', border: '1px solid rgba(255,255,255,0.14)', background: '#0b0f19' }}>
                  <img src={item.imageUrl} alt={item.outfitName} style={{ width: '100%', height: 240, objectFit: 'contain', display: 'block', background: '#0b0f19' }} />
                  <div style={{ padding: 10 }}>
                    <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 2 }}>{item.outfitName}</div>
                    <div style={{ fontSize: 11, opacity: 0.6, marginBottom: 8 }}>{item.savedAt}</div>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <a
                        href={getDownloadUrl(item.jobId, 'final')}
                        style={{ flex: 1, textAlign: 'center', padding: '6px 8px', borderRadius: 6, border: '1px solid rgba(212,175,55,0.55)', color: '#f5e6a3', fontSize: 11, textDecoration: 'none' }}
                      >
                        Download
                      </a>
                      <button
                        type="button"
                        onClick={() => handleRemoveSavedLook(item.id)}
                        style={{ padding: '6px 8px', borderRadius: 6, border: '1px solid rgba(244,63,94,0.45)', background: 'transparent', color: '#fb7185', fontSize: 11, cursor: 'pointer' }}
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {message && (
        <div
          style={{
            marginBottom: 16,
            padding: '10px 16px',
            borderRadius: 10,
            border: '1px solid rgba(255,255,255,0.2)',
            background: message.type === 'error' ? 'rgba(244,63,94,0.2)' : 'rgba(16,185,129,0.16)',
            fontSize: 13,
          }}
        >
          {message.text}
        </div>
      )}

      {/* STEP 1: ONLY PHOTO UPLOAD */}
      {step === 'photo' && (
        <div
          style={{
            maxWidth: 520,
            margin: '40px auto',
            padding: 36,
            borderRadius: 18,
            border: '1px solid rgba(212,175,55,0.35)',
            background: 'rgba(255,255,255,0.03)',
            textAlign: 'center',
          }}
        >
          <h2 style={{ margin: '0 0 10px', fontSize: '1.4rem' }}>Upload Your Photo</h2>
          <p style={{ margin: '0 0 24px', opacity: 0.7, fontSize: 13 }}>
            JPG, PNG, or WebP — full-body front photo works best.
          </p>
          <input
            id="live-person-upload"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => handlePersonSelected(e.target.files?.[0] || null)}
            style={{ display: 'none' }}
          />
          <label
            htmlFor="live-person-upload"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: '14px 32px',
              borderRadius: 12,
              background: 'linear-gradient(135deg, #d4af37, #b89228)',
              color: '#0b0b0b',
              fontWeight: 700,
              fontSize: 14,
              cursor: 'pointer',
              letterSpacing: '0.04em',
            }}
          >
            Upload Your Photo
          </label>
        </div>
      )}

      {/* STEP 2: CLOTHES SELECTION + LIVE TRY-ON PREVIEW */}
      {step === 'clothes' && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: 20 }}>
          {/* Left: Clothes Selection */}
          <div style={{ padding: 20, borderRadius: 14, border: '1px solid rgba(255,255,255,0.12)', background: 'rgba(255,255,255,0.03)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <h3 style={{ margin: 0 }}>Choose Outfit</h3>
              <button
                type="button"
                onClick={() => setStep('photo')}
                style={{
                  background: 'transparent',
                  border: '1px solid rgba(255,255,255,0.2)',
                  color: '#cbd5e1',
                  padding: '5px 12px',
                  borderRadius: 8,
                  fontSize: 12,
                  cursor: 'pointer',
                }}
              >
                Change My Photo
              </button>
            </div>

            {/* Catalog Clothes Grid */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(105px, 1fr))', gap: 10, maxHeight: 280, overflowY: 'auto', marginBottom: 14, paddingRight: 4 }}>
              {TRYON_GARMENTS.slice(0, 12).map((g) => (
                <button
                  key={g.id}
                  type="button"
                  onClick={() => handleSelectCatalogGarment(g)}
                  style={{
                    padding: 6,
                    borderRadius: 10,
                    border: selectedCatalogId === g.id ? '2px solid #d4af37' : '1px solid rgba(255,255,255,0.12)',
                    background: '#0b0f19',
                    color: '#f1f5f9',
                    cursor: 'pointer',
                    textAlign: 'center',
                  }}
                >
                  <img src={g.image} alt={g.name} style={{ width: '100%', height: 95, objectFit: 'cover', borderRadius: 6, display: 'block', marginBottom: 4 }} />
                  <span style={{ fontSize: 11, display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{g.name}</span>
                </button>
              ))}
            </div>

            {/* Or Upload Custom Outfit */}
            <div style={{ marginBottom: 14 }}>
              <input
                id="live-cloth-upload"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={(e) => handleClothingChange(e.target.files?.[0] || null)}
                style={{ display: 'none' }}
              />
              <label
                htmlFor="live-cloth-upload"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  padding: '10px 14px',
                  borderRadius: 10,
                  border: '1px dashed rgba(212,175,55,0.6)',
                  background: 'rgba(212,175,55,0.06)',
                  color: '#f5e6a3',
                  fontWeight: 600,
                  fontSize: 13,
                  cursor: 'pointer',
                }}
              >
                {clothingFile && !selectedCatalogId ? `Selected: ${clothingFile.name}` : 'Or Upload Custom Outfit'}
              </label>
            </div>

            <label style={{ display: 'block', marginBottom: 14, fontSize: 12, color: '#cbd5e1' }}>
              Outfit Type
              <select
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                style={{
                  display: 'block',
                  marginTop: 6,
                  width: '100%',
                  padding: 9,
                  borderRadius: 8,
                  background: '#0b0f19',
                  color: '#f1f5f9',
                  border: '1px solid rgba(255,255,255,0.2)',
                }}
              >
                <option value="auto">Auto Detect {detected?.label ? `(${detected.label})` : ''}</option>
                <option value="upper_body">Upper Body (Shirt / Top / Jacket)</option>
                <option value="lower_body">Lower Body (Pants / Trousers)</option>
                <option value="dresses">Full Dress</option>
              </select>
            </label>

            <button
              type="button"
              disabled={busy || isProcessing || !personFile || !clothingFile}
              onClick={handleRunTryOn}
              style={{
                width: '100%',
                padding: '13px 16px',
                borderRadius: 10,
                border: 'none',
                background: 'linear-gradient(135deg, #d4af37, #b89228)',
                color: '#0b0b0b',
                fontWeight: 700,
                fontSize: 14,
                cursor: busy || isProcessing || !clothingFile ? 'not-allowed' : 'pointer',
                opacity: busy || isProcessing || !clothingFile ? 0.55 : 1,
              }}
            >
              {isProcessing ? 'Trying on your outfit...' : 'Try On'}
            </button>

            {isProcessing && (
              <div style={{ marginTop: 16 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
                  <span>{friendlyStep}</span>
                  <strong>{progressPct}%</strong>
                </div>
                <div style={{ width: '100%', height: 7, borderRadius: 999, background: 'rgba(255,255,255,0.1)', overflow: 'hidden' }}>
                  <div style={{ width: `${Math.max(8, progressPct)}%`, height: '100%', background: 'linear-gradient(90deg, #d4af37, #f5e6a3)', transition: 'width 0.4s ease' }} />
                </div>
              </div>
            )}
          </div>

          {/* Right: Preview + Studio Lighting */}
          <div style={{ padding: 20, borderRadius: 14, border: '1px solid rgba(255,255,255,0.12)', background: 'rgba(255,255,255,0.03)' }}>
            <h3 style={{ marginTop: 0 }}>Your Try-On Preview</h3>
            <div style={{ minHeight: 440, borderRadius: 12, background: '#0b0f19', display: 'flex', alignItems: 'center', justifyContent: 'center', overflow: 'hidden', marginBottom: 14, padding: 10 }}>
              {isProcessing ? (
                <div style={{ textAlign: 'center', padding: 24 }}>
                  <div style={{ width: 42, height: 42, margin: '0 auto 14px', borderRadius: '50%', border: '3px solid rgba(255,255,255,0.15)', borderTopColor: '#d4af37', animation: 'spin 0.9s linear infinite' }} />
                  <p style={{ margin: 0, fontSize: 15, fontWeight: 600 }}>Creating your look...</p>
                  <p style={{ margin: '6px 0 0', fontSize: 12, opacity: 0.65 }}>{friendlyStep}</p>
                  <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
                </div>
              ) : resultUrl ? (
                <img src={resultUrl} alt="Virtual Try-On Result" style={{ maxWidth: '100%', maxHeight: 540, objectFit: 'contain' }} />
              ) : personPreview ? (
                <img src={personPreview} alt="Your Uploaded Photo" style={{ maxWidth: '100%', maxHeight: 520, objectFit: 'contain' }} />
              ) : (
                <span style={{ opacity: 0.6, fontSize: 13 }}>Select an outfit and click Try On.</span>
              )}
            </div>

            {job?.result?.result_path && (
              <>
                <label style={{ display: 'block', fontSize: 12, marginBottom: 8 }}>
                  Studio Lighting Intensity: {intensity}%
                  <input type="range" min="0" max="100" value={intensity} onChange={(e) => setIntensity(Number(e.target.value))} style={{ width: '100%', accentColor: '#d4af37' }} />
                </label>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(115px, 1fr))', gap: 8, marginBottom: 12 }}>
                  {LIGHTING_PRESETS.map(([id, label]) => (
                    <button key={id} type="button" disabled={relightBusy} onClick={() => handleRelight(id)} style={{ padding: '7px 10px', fontSize: 12, cursor: 'pointer', borderRadius: 8, background: '#161f33', color: '#f1f5f9', border: '1px solid rgba(255,255,255,0.16)' }}>
                      {label}
                    </button>
                  ))}
                  <button type="button" disabled={relightBusy} onClick={() => handleRelight('reset')} style={{ padding: '7px 10px', fontSize: 12, cursor: 'pointer', borderRadius: 8, background: 'transparent', color: '#cbd5e1', border: '1px solid rgba(255,255,255,0.2)' }}>
                    Reset
                  </button>
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
                  <button
                    type="button"
                    onClick={handleSaveLook}
                    style={{
                      padding: '9px 18px',
                      borderRadius: 8,
                      border: 'none',
                      background: 'linear-gradient(135deg, #d4af37, #b89228)',
                      color: '#0b0b0b',
                      fontSize: 13,
                      fontWeight: 700,
                      cursor: 'pointer',
                    }}
                  >
                    Save Look
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowSavedPanel(true)}
                    style={{
                      padding: '9px 18px',
                      borderRadius: 8,
                      border: '1px solid rgba(255,255,255,0.25)',
                      background: 'transparent',
                      color: '#f1f5f9',
                      fontSize: 13,
                      fontWeight: 600,
                      cursor: 'pointer',
                    }}
                  >
                    View Saved ({savedLooks.length})
                  </button>
                  <a href={getDownloadUrl(job.job_id, relightUrl ? 'studio' : 'final')} style={{ display: 'inline-block', padding: '9px 18px', borderRadius: 8, border: '1px solid rgba(212,175,55,0.6)', color: '#f5e6a3', textDecoration: 'none', fontSize: 13, fontWeight: 600 }}>
                    Download Final Image
                  </a>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
