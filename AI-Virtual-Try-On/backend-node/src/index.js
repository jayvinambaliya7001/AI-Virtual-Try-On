require('dotenv').config();
const path = require('path');
const fs = require('fs');
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const axios = require('axios');

const zlib = require('zlib');
const {
  BASE_DIR,
  PIPELINE_MODELS,
  initDatabase,
  getActiveJob,
  generateNextJobId,
  createJob,
  getNextQueuedJob,
  markJobRunning,
  cancelQueuedJob,
  getQueueSummary,
  resetJobForRetry,
  recordWebhookEventIfNew,
  updateModelExecution,
  markJobCompleted,
  markJobFailed,
  getJobDetails,
  getJobHistory,
  getJobHistoryPaginated,
  softDeleteJob,
  restoreJob,
} = require('./db');
const cache = require('./cache');
const sse = require('./sse');
const { verifyWebhookSignature } = require('./webhookAuth');

const PORT = Number(process.env.PORT || 4000);
const HOST = process.env.HOST || '127.0.0.1';
const PYTHON_API_URL = (process.env.PYTHON_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

const UPLOADS_DIR = path.join(BASE_DIR, 'uploads');
const OUTPUTS_DIR = path.join(BASE_DIR, 'outputs');
const LOGS_DIR = path.join(BASE_DIR, 'logs');
fs.mkdirSync(UPLOADS_DIR, { recursive: true });
fs.mkdirSync(OUTPUTS_DIR, { recursive: true });
fs.mkdirSync(LOGS_DIR, { recursive: true });

initDatabase();

const app = express();
app.use(
  cors({
    origin: [
      'http://localhost:5173',
      'http://127.0.0.1:5173',
      'http://localhost:5174',
      'http://127.0.0.1:5174',
      'http://localhost:3000',
      'http://127.0.0.1:3000',
    ],
  })
);

// Preserve rawBody for HMAC webhook signature verification
app.use(
  express.json({
    limit: '2mb',
    verify: (req, _res, buf) => {
      req.rawBody = buf;
    },
  })
);

// Lightweight per-IP rate limiter for API routes (default 120 req/min)
const RATE_LIMIT_MAX = Math.max(20, Number(process.env.RATE_LIMIT_MAX_PER_MIN || 120));
const rateBuckets = new Map();
app.use('/api', (req, res, next) => {
  const ip = req.ip || req.socket?.remoteAddress || 'local';
  const now = Date.now();
  const bucket = rateBuckets.get(ip);
  if (!bucket || now > bucket.resetAt) {
    if (rateBuckets.size > 5000) rateBuckets.clear();
    rateBuckets.set(ip, { count: 1, resetAt: now + 60000 });
    return next();
  }
  bucket.count += 1;
  if (bucket.count > RATE_LIMIT_MAX) {
    res.setHeader('Retry-After', String(Math.ceil((bucket.resetAt - now) / 1000)));
    return res.status(429).json({ error: 'Too many requests. Please slow down.' });
  }
  return next();
});

// Security headers + built-in Brotli/Gzip compression for JSON responses (>= 1 KB)
app.use((req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');

  const origJson = res.json.bind(res);
  res.json = (body) => {
    try {
      const accept = String(req.headers['accept-encoding'] || '');
      const raw = Buffer.from(JSON.stringify(body), 'utf8');
      if (raw.length >= 1024 && !res.headersSent) {
        res.setHeader('Vary', 'Accept-Encoding');
        res.setHeader('Content-Type', 'application/json; charset=utf-8');
        if (accept.includes('br')) {
          const compressed = zlib.brotliCompressSync(raw);
          res.setHeader('Content-Encoding', 'br');
          return res.send(compressed);
        }
        if (accept.includes('gzip')) {
          const compressed = zlib.gzipSync(raw);
          res.setHeader('Content-Encoding', 'gzip');
          return res.send(compressed);
        }
      }
    } catch {
      // Fallback to plain JSON on any compression issue
    }
    return origJson(body);
  };
  next();
});

// Serve uploaded & generated files locally with browser/CDN cache headers
app.use('/uploads', express.static(UPLOADS_DIR, { maxAge: '1h', immutable: false }));
app.use('/outputs', express.static(OUTPUTS_DIR, { maxAge: '1h', immutable: false }));

// STYLE AI UI support: three-photo body capture storage + avatar health/customize routes
const { router: bodyPhotosRouter, BODY_PHOTOS_DIR } = require('./bodyPhotos');
const avatarRouter = require('./avatar');
app.use('/api/body-photos/files', express.static(BODY_PHOTOS_DIR));
app.use('/api/body-photos', bodyPhotosRouter);
app.use('/api/avatar', avatarRouter);

const ALLOWED_MIME = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp']);
const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024; // 15 MB

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase() || '.png';
    const isCloth = file.fieldname === 'clothingImage' || file.fieldname === 'clothingImages';
    const safeBase = isCloth ? 'clothing' : 'person';
    const unique = `${Date.now()}-${Math.round(Math.random() * 1e6)}`;
    cb(null, `${safeBase}-${unique}${ext}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: MAX_FILE_SIZE_BYTES },
  fileFilter: (_req, file, cb) => {
    if (!ALLOWED_MIME.has((file.mimetype || '').toLowerCase())) {
      return cb(new Error(`Unsupported image type: ${file.mimetype}. Allowed: JPG, PNG, WEBP.`));
    }
    return cb(null, true);
  },
});

function toRelPosix(absPath) {
  return path.relative(BASE_DIR, absPath).split(path.sep).join('/');
}

function resolveWorkspaceFile(relOrAbs) {
  const resolved = path.isAbsolute(relOrAbs) ? relOrAbs : path.resolve(BASE_DIR, relOrAbs);
  if (!resolved.startsWith(BASE_DIR)) {
    throw new Error('Invalid file path outside workspace');
  }
  return resolved;
}

async function healthHandler(_req, res) {
  let pythonHealth = null;
  try {
    const resp = await axios.get(`${PYTHON_API_URL}/health`, { timeout: 2500 });
    pythonHealth = resp.data;
  } catch (err) {
    pythonHealth = { status: 'unavailable', error: err.message };
  }
  res.json({
    status: 'ok',
    service: 'node-backend',
    tryon_model: 'Leffa',
    python: pythonHealth,
  });
}

app.get('/health', healthHandler);
app.get('/api/health', healthHandler);

app.post('/api/tryon/detect-category', upload.single('clothingImage'), async (req, res) => {
  const file = req.file;
  if (!file) {
    return res.status(400).json({ error: 'clothingImage file is required.' });
  }
  try {
    const form = new FormData();
    const buf = fs.readFileSync(file.path);
    const blob = new Blob([buf], { type: file.mimetype || 'image/jpeg' });
    form.append('clothing_image', blob, file.originalname || path.basename(file.path));
    const resp = await fetch(`${PYTHON_API_URL}/api/tryon/detect-category`, {
      method: 'POST',
      body: form,
    });
    const data = await resp.json();
    if (!resp.ok) {
      return res.status(resp.status).json({ error: data?.detail || 'Category detection failed.' });
    }
    return res.json(data);
  } catch (err) {
    return res.status(503).json({ error: `Python AI service unavailable: ${err.message}` });
  } finally {
    try {
      fs.unlinkSync(file.path);
    } catch {
      // ignore cleanup error
    }
  }
});

app.get('/api/tryon/leffa/status', async (_req, res) => {
  try {
    const resp = await axios.get(`${PYTHON_API_URL}/api/tryon/leffa/status`, { timeout: 2500 });
    return res.json(resp.data);
  } catch (err) {
    return res.status(503).json({
      model_name: 'Leffa',
      status: 'Failed',
      loaded: false,
      error: `Python AI service unavailable: ${err.message}`,
    });
  }
});

// 1. Upload person & clothing images
app.post(
  '/api/tryon/upload',
  upload.fields([
    { name: 'personImage', maxCount: 1 },
    { name: 'clothingImage', maxCount: 1 },
  ]),
  (req, res) => {
    const personFile = req.files?.personImage?.[0];
    const clothingFile = req.files?.clothingImage?.[0];

    if (!personFile || !clothingFile) {
      return res.status(400).json({
        error: 'Both personImage and clothingImage files are required.',
      });
    }

    const personRel = toRelPosix(personFile.path);
    const clothingRel = toRelPosix(clothingFile.path);

    return res.json({
      personImagePath: personRel,
      clothingImagePath: clothingRel,
      personPreviewUrl: `/${personRel}`,
      clothingPreviewUrl: `/${clothingRel}`,
    });
  }
);

// 1b. Upload multiple person & clothing images for batch queue processing
app.post(
  '/api/tryon/upload-batch',
  upload.fields([
    { name: 'personImages', maxCount: 20 },
    { name: 'clothingImages', maxCount: 20 },
  ]),
  (req, res) => {
    const personFiles = req.files?.personImages || [];
    const clothingFiles = req.files?.clothingImages || [];

    if (personFiles.length === 0 || clothingFiles.length === 0) {
      return res.status(400).json({
        error: 'Select at least 1 person image and 1 clothing image.',
      });
    }

    const pairs = [];
    if (personFiles.length === clothingFiles.length) {
      for (let i = 0; i < personFiles.length; i += 1) {
        pairs.push({ person: personFiles[i], cloth: clothingFiles[i] });
      }
    } else if (personFiles.length === 1) {
      for (const cf of clothingFiles) pairs.push({ person: personFiles[0], cloth: cf });
    } else if (clothingFiles.length === 1) {
      for (const pf of personFiles) pairs.push({ person: pf, cloth: clothingFiles[0] });
    } else {
      for (const pf of personFiles) {
        for (const cf of clothingFiles) {
          if (pairs.length >= 20) break;
          pairs.push({ person: pf, cloth: cf });
        }
      }
    }

    const resultPairs = pairs.map(({ person, cloth }) => {
      const pRel = toRelPosix(person.path);
      const cRel = toRelPosix(cloth.path);
      return {
        personImagePath: pRel,
        clothingImagePath: cRel,
        personPreviewUrl: `/${pRel}`,
        clothingPreviewUrl: `/${cRel}`,
      };
    });

    return res.json({
      count: resultPairs.length,
      pairs: resultPairs,
    });
  }
);

let isDispatchingQueue = false;

async function processNextQueuedJob() {
  if (isDispatchingQueue) return;
  isDispatchingQueue = true;
  try {
    // Dispatch ALL queued jobs immediately so none sit in 'queued' state.
    // Python's per-stage GPU mutex (acquire_model_lock) safely interleaves GPU
    // forward passes across all running jobs without causing 4 GB VRAM OOM.
    while (true) {
      const nextJob = getNextQueuedJob();
      if (!nextJob) break;

      const jobId = nextJob.job_id;
      markJobRunning(jobId);
      sse.broadcast(jobId, 'snapshot', enrichJobPayload(getJobDetails(jobId)));

      try {
        await axios.post(
          `${PYTHON_API_URL}/api/v1/pipeline/start`,
          {
            jobId,
            personImagePath: nextJob.person_image,
            clothingImagePath: nextJob.clothing_image,
            garmentCategory: nextJob.garment_category || 'upper_body',
            notifyWebhook: true,
          },
          { timeout: 10000 }
        );
        console.log(`[Concurrent] Started job: ${jobId}`);
      } catch (err) {
        const errMsg =
          err.response?.data?.detail ||
          `Python AI service unavailable at ${PYTHON_API_URL}: ${err.message}`;
        const failedAt = new Date().toISOString();
        updateModelExecution(jobId, PIPELINE_MODELS[0], {
          status: 'failed',
          completedAt: failedAt,
          errorMessage: errMsg,
        });
        markJobFailed(jobId, failedAt);
        sse.broadcast(jobId, 'job_failed', getJobDetails(jobId));
      }
    }
  } finally {
    isDispatchingQueue = false;
  }
}

// 2b. Enqueue multiple photo pairs and process strictly sequentially (FIFO GPU Queue)
app.post('/api/tryon/batch/start', async (req, res) => {
  const { items = [], garmentCategory = 'upper_body' } = req.body || {};
  if (!Array.isArray(items) || items.length === 0) {
    return res.status(400).json({ error: 'items array is required and cannot be empty.' });
  }
  if (items.length > 20) {
    return res.status(400).json({ error: 'Maximum 20 photos allowed per batch.' });
  }

  const createdJobs = [];
  for (const item of items) {
    const pPath = item?.personImagePath;
    const cPath = item?.clothingImagePath;
    const cat = item?.garmentCategory || garmentCategory || 'upper_body';
    if (!pPath || !cPath) continue;
    try {
      const absP = resolveWorkspaceFile(pPath);
      const absC = resolveWorkspaceFile(cPath);
      if (!fs.existsSync(absP) || !fs.existsSync(absC)) continue;
    } catch {
      continue;
    }
    const jobId = generateNextJobId();
    createJob(jobId, pPath, cPath, new Date().toISOString(), 'queued', cat);
    createdJobs.push(enrichJobPayload(getJobDetails(jobId)));
  }

  if (createdJobs.length === 0) {
    return res.status(400).json({ error: 'No valid person/clothing image pairs found to queue.' });
  }

  // Trigger FIFO dispatcher right away (will start first job if GPU is free)
  processNextQueuedJob();

  // Wait briefly so caller receives updated 'running' status on the first job when idle
  await new Promise((r) => setTimeout(r, 250));
  const refreshedJobs = createdJobs.map((j) => enrichJobPayload(getJobDetails(j.job_id)));

  return res.status(201).json({
    queuedCount: refreshedJobs.length,
    jobs: refreshedJobs,
    queue: getQueueSummary(),
  });
});

// 2c. Inspect active + queued jobs (with live CPU prefetch overlap status)
app.get('/api/tryon/queue', async (_req, res) => {
  const queue = getQueueSummary();
  const activeJob = queue.find((j) => j.status === 'running') || null;
  const queuedJobs = queue.filter((j) => j.status === 'queued');
  let prefetch = null;
  try {
    const pfResp = await axios.get(`${PYTHON_API_URL}/api/v1/pipeline/prefetch/status`, { timeout: 1500 });
    prefetch = pfResp.data;
  } catch {
    prefetch = null;
  }
  return res.json({
    activeJob,
    queuedJobs,
    queue,
    prefetch,
  });
});

// 2d. Cancel a queued job before it starts running
app.post('/api/tryon/queue/cancel/:jobId', (req, res) => {
  const ok = cancelQueuedJob(req.params.jobId, new Date().toISOString());
  if (!ok) {
    return res.status(400).json({ error: 'Job is not in queued state (already running or finished).' });
  }
  return res.json({ ok: true, jobId: req.params.jobId, queue: getQueueSummary() });
});

// 2. Start sequential AI pipeline (enqueues automatically if another job is already running)
app.post('/api/tryon/start', async (req, res) => {
  const { personImagePath, clothingImagePath, garmentCategory = 'upper_body' } = req.body || {};
  if (!personImagePath || !clothingImagePath) {
    return res.status(400).json({ error: 'personImagePath and clothingImagePath are required.' });
  }

  let absPerson;
  let absClothing;
  try {
    absPerson = resolveWorkspaceFile(personImagePath);
    absClothing = resolveWorkspaceFile(clothingImagePath);
  } catch (err) {
    return res.status(400).json({ error: err.message });
  }

  if (!fs.existsSync(absPerson) || !fs.existsSync(absClothing)) {
    return res.status(400).json({ error: 'Uploaded person or clothing image not found on disk.' });
  }

  const jobId = generateNextJobId();
  const createdAt = new Date().toISOString();
  // Always enqueue cleanly — starts immediately if GPU is idle, or runs automatically after active job finishes (with CPU prefetch overlap)
  createJob(jobId, personImagePath, clothingImagePath, createdAt, 'queued', garmentCategory);

  processNextQueuedJob();
  await new Promise((r) => setTimeout(r, 250));
  const updated = enrichJobPayload(getJobDetails(jobId));

  return res.status(201).json({
    jobId,
    status: updated.status,
    job: updated,
    queue: getQueueSummary(),
  });
});

// Retry an existing failed job (enqueues automatically if another job is currently running)
app.post('/api/tryon/retry/:jobId', async (req, res) => {
  const { jobId } = req.params;
  const existing = getJobDetails(jobId);
  if (!existing) {
    return res.status(404).json({ error: `Job ${jobId} not found.` });
  }
  if (existing.status === 'running') {
    return res.status(409).json({ error: `Job ${jobId} is already running.` });
  }

  resetJobForRetry(jobId, 'queued');
  sse.broadcast(jobId, 'snapshot', enrichJobPayload(getJobDetails(jobId)));

  processNextQueuedJob();
  await new Promise((r) => setTimeout(r, 250));
  const updated = enrichJobPayload(getJobDetails(jobId));
  return res.json({
    jobId,
    status: updated.status,
    job: updated,
    queue: getQueueSummary(),
  });
});

function enrichJobPayload(job) {
  if (!job) return null;
  const jobDir = path.join(OUTPUTS_DIR, job.job_id);
  const artifacts = {};
  const pickExisting = (...names) => names.find((n) => fs.existsSync(path.join(jobDir, n))) || null;
  const artifactFiles = {
    leffa: pickExisting('05_final_tryon.png'),
    realesrgan: pickExisting('06_realesrgan_enhanced.png'),
    gfpgan: pickExisting('07_gfpgan_face_restored.png'),
    opencv_enhanced: pickExisting('08_final_enhanced.png'),
    // Final deliverable is the automatic Studio-Background compositing (09); fall back to 08 for legacy jobs.
    opencv_final: pickExisting('09_studio_final.png', '08_final_enhanced.png'),
    studio: pickExisting('09_studio_final.png', 'studio_final.png'),
  };
  for (const [k, fname] of Object.entries(artifactFiles)) {
    if (fname) {
      artifacts[k] = toRelPosix(path.join(jobDir, fname));
    } else {
      artifacts[k] = null;
    }
  }
  let qualityReport = null;
  const qrPath = path.join(jobDir, 'quality_report.json');
  if (fs.existsSync(qrPath)) {
    try {
      qualityReport = JSON.parse(fs.readFileSync(qrPath, 'utf-8'));
    } catch {
      qualityReport = null;
    }
  }
  return {
    ...job,
    artifacts,
    quality_report: qualityReport,
  };
}

// AI Studio — Fixed Light Grey (#E8E8E8) Background + Independent Lighting proxy routes
app.get('/api/studio/config', async (_req, res) => {
  try {
    const resp = await axios.get(`${PYTHON_API_URL}/api/studio/config`, { timeout: 10000 });
    return res.json(resp.data);
  } catch (err) {
    return res.status(err.response?.status || 503).json({ error: err.response?.data?.detail || err.message });
  }
});

for (const action of [
  'apply-fixed-background',
  'apply-lighting-preset',
  'relight',
  'relight/reset',
  'update-lighting',
  'update-shadow',
  'render-final',
]) {
  app.post(`/api/studio/${action}`, async (req, res) => {
    try {
      const resp = await axios.post(`${PYTHON_API_URL}/api/studio/${action}`, req.body || {}, { timeout: 600000 });
      return res.json(resp.data);
    } catch (err) {
      return res.status(err.response?.status || 503).json({ error: err.response?.data?.detail || err.message });
    }
  });
}

app.post('/api/relight', upload.fields([{ name: 'image', maxCount: 1 }, { name: 'person_mask', maxCount: 1 }]), async (req, res) => {
  const imgFile = req.files?.image?.[0];
  const maskFile = req.files?.person_mask?.[0];
  try {
    if (imgFile || maskFile) {
      if (!imgFile || !maskFile) {
        return res.status(400).json({ error: "Both 'image' and 'person_mask' files are required." });
      }
      const form = new FormData();
      form.append('image', new Blob([fs.readFileSync(imgFile.path)], { type: imgFile.mimetype || 'image/png' }), imgFile.originalname || 'image.png');
      form.append('person_mask', new Blob([fs.readFileSync(maskFile.path)], { type: maskFile.mimetype || 'image/png' }), maskFile.originalname || 'mask.png');
      form.append('lighting_preset', String(req.body?.lighting_preset || req.body?.presetName || 'natural'));
      form.append('intensity', String(req.body?.intensity ?? '100'));
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 600000);
      let resp;
      try {
        resp = await fetch(`${PYTHON_API_URL}/api/relight`, { method: 'POST', body: form, signal: controller.signal });
      } finally {
        clearTimeout(timer);
      }
      const text = await resp.text();
      let data;
      try {
        data = JSON.parse(text);
      } catch {
        data = { error: text || `Python service returned HTTP ${resp.status}` };
      }
      if (!resp.ok) {
        return res.status(resp.status).json({ error: data.detail || data.error || `Relight failed (HTTP ${resp.status})` });
      }
      return res.json(data);
    }
    const resp = await axios.post(`${PYTHON_API_URL}/api/relight`, req.body || {}, { timeout: 600000 });
    return res.json(resp.data);
  } catch (err) {
    const status = err.response?.status || (err.name === 'AbortError' ? 504 : 503);
    const message =
      err.response?.data?.detail ||
      err.response?.data?.error ||
      (err.name === 'AbortError' ? 'Relight request timed out.' : err.message);
    return res.status(status).json({ error: message });
  } finally {
    for (const f of [imgFile, maskFile]) {
      if (f) {
        try { fs.unlinkSync(f.path); } catch {}
      }
    }
  }
});

// High-Performance Background Relighting proxy routes (Fast Mode OpenCV + Advanced AI Mode IC-Light)
app.get('/api/studio/bg-relight/presets', async (_req, res) => {
  try {
    const resp = await axios.get(`${PYTHON_API_URL}/api/studio/bg-relight/presets`, { timeout: 10000 });
    return res.json(resp.data);
  } catch (err) {
    return res.status(err.response?.status || 503).json({ error: err.response?.data?.detail || err.message });
  }
});

app.get('/api/studio/bg-relight/cache-stats', async (_req, res) => {
  try {
    const resp = await axios.get(`${PYTHON_API_URL}/api/studio/bg-relight/cache-stats`, { timeout: 5000 });
    return res.json(resp.data);
  } catch (err) {
    return res.status(err.response?.status || 503).json({ error: err.response?.data?.detail || err.message });
  }
});

for (const action of ['bg-relight/apply', 'bg-relight/export']) {
  app.post(`/api/studio/${action}`, async (req, res) => {
    try {
      const resp = await axios.post(`${PYTHON_API_URL}/api/studio/${action}`, req.body || {}, { timeout: 120000 });
      return res.json(resp.data);
    } catch (err) {
      return res.status(err.response?.status || 503).json({ error: err.response?.data?.detail || err.message });
    }
  });
}

app.get('/api/studio/relight/status/:jobId', async (req, res) => {
  try {
    const resp = await axios.get(`${PYTHON_API_URL}/api/studio/relight/status/${encodeURIComponent(req.params.jobId)}`, { timeout: 10000 });
    return res.json(resp.data);
  } catch (err) {
    return res.status(err.response?.status || 503).json({ error: err.response?.data?.detail || err.message });
  }
});

app.get('/api/studio/relight/result/:jobId/:presetName', async (req, res) => {
  try {
    const resp = await axios.get(`${PYTHON_API_URL}/api/studio/relight/result/${encodeURIComponent(req.params.jobId)}/${encodeURIComponent(req.params.presetName)}`, { timeout: 10000 });
    return res.json(resp.data);
  } catch (err) {
    return res.status(err.response?.status || 503).json({ error: err.response?.data?.detail || err.message });
  }
});

// 3. Job details
app.get('/api/tryon/job/:jobId', (req, res) => {
  const job = getJobDetails(req.params.jobId);
  if (!job) {
    return res.status(404).json({ error: 'Job not found' });
  }
  return res.json(enrichJobPayload(job));
});

// 4. Final result metadata
app.get('/api/tryon/result/:jobId', (req, res) => {
  const job = enrichJobPayload(getJobDetails(req.params.jobId));
  if (!job) {
    return res.status(404).json({ error: 'Job not found' });
  }
  return res.json({
    jobId: job.job_id,
    status: job.status,
    personImage: job.person_image,
    clothingImage: job.clothing_image,
    resultPath: job.result?.result_path || null,
    artifacts: job.artifacts,
    qualityReport: job.quality_report,
    downloadUrl: job.result?.result_path ? `/api/tryon/download/${job.job_id}` : null,
  });
});

// Download result or intermediate enhancement artifact (?stage=leffa|realesrgan|gfpgan|final)
app.get('/api/tryon/download/:jobId', (req, res) => {
  const job = getJobDetails(req.params.jobId);
  if (!job) {
    return res.status(404).json({ error: 'Job not found.' });
  }
  const stage = String(req.query.stage || 'final').toLowerCase();
  const stageMap = {
    leffa: { file: '05_final_tryon.png', downloadName: `${job.job_id}_05_leffa.png` },
    realesrgan: { file: '06_realesrgan_enhanced.png', downloadName: `${job.job_id}_06_realesrgan.png` },
    gfpgan: { file: '07_gfpgan_face_restored.png', downloadName: `${job.job_id}_07_gfpgan.png` },
    opencv_enhanced: { file: '08_final_enhanced.png', downloadName: `${job.job_id}_08_final_enhanced.png` },
    studio: {
      file: fs.existsSync(path.join(OUTPUTS_DIR, job.job_id, '09_studio_final.png'))
        ? '09_studio_final.png'
        : 'studio_final.png',
      downloadName: `${job.job_id}_09_studio_final.png`,
    },
    studio_enhanced: { file: 'studio_enhanced.png', downloadName: `${job.job_id}_studio_enhanced.png` },
  };
  let absPath = null;
  let downloadName = `${job.job_id}_08_final_enhanced.png`;
  if (stageMap[stage]) {
    absPath = path.join(OUTPUTS_DIR, job.job_id, stageMap[stage].file);
    downloadName = stageMap[stage].downloadName;
  } else if (job.result?.result_path) {
    absPath = resolveWorkspaceFile(job.result.result_path);
    downloadName = `${job.job_id}_${path.basename(absPath)}`;
  }
  if (!absPath || !fs.existsSync(absPath)) {
    return res.status(404).json({ error: `Requested output (${stage}) not available for this job.` });
  }
  return res.download(absPath, downloadName);
});

// 5. History (server-side pagination + search + status filter + TTL cache)
app.get('/api/tryon/history', (req, res) => {
  const page = Math.max(1, Number(req.query.page) || 1);
  const limit = Math.max(1, Math.min(100, Number(req.query.limit) || 20));
  const search = String(req.query.search || '').trim();
  const status = String(req.query.status || '').trim().toLowerCase();
  const cacheKey = `history:${page}:${limit}:${search}:${status}`;

  const cached = cache.get(cacheKey);
  if (cached) {
    res.setHeader('X-Cache', 'HIT');
    return res.json(cached);
  }

  const data = getJobHistoryPaginated({ page, limit, search, status });
  cache.set(cacheKey, data, 10000);
  res.setHeader('X-Cache', 'MISS');
  return res.json(data);
});

// Soft delete + Undo restore endpoints
app.delete('/api/tryon/history/:jobId', (req, res) => {
  const ok = softDeleteJob(req.params.jobId);
  if (!ok) {
    return res.status(404).json({ error: 'Job not found or already deleted.' });
  }
  cache.invalidatePrefix('history:');
  return res.json({ ok: true, jobId: req.params.jobId, canUndo: true });
});

app.post('/api/tryon/history/:jobId/restore', (req, res) => {
  const ok = restoreJob(req.params.jobId);
  if (!ok) {
    return res.status(404).json({ error: 'Deleted job not found to restore.' });
  }
  cache.invalidatePrefix('history:');
  return res.json({ ok: true, jobId: req.params.jobId, restored: true });
});

// Cache stats endpoint (for monitoring hit rate)
app.get('/api/cache/stats', (_req, res) => {
  return res.json(cache.getStats());
});

// 6. Signed Webhook: stage progress
app.post('/api/webhooks/tryon-progress', verifyWebhookSignature, (req, res) => {
  const { eventId, jobId, model, status, outputPath, startedAt, completedAt, duration, errorMessage } =
    req.body || {};

  if (!jobId || !model || !status) {
    return res.status(400).json({ error: 'Missing required fields: jobId, model, status' });
  }

  const job = getJobDetails(jobId);
  if (!job) {
    return res.status(404).json({ error: `Unknown jobId: ${jobId}` });
  }

  if (!recordWebhookEventIfNew(eventId || req.get('X-Event-Id'), jobId)) {
    return res.json({ ok: true, duplicate: true });
  }

  updateModelExecution(jobId, model, {
    status,
    startedAt,
    completedAt,
    duration,
    outputPath,
    errorMessage,
  });

  const updatedJob = getJobDetails(jobId);
  sse.broadcast(jobId, 'stage_update', {
    jobId,
    model,
    status,
    outputPath,
    startedAt,
    completedAt,
    duration,
    errorMessage,
    job: updatedJob,
  });

  return res.json({ ok: true });
});

// 7. Signed Webhook: job completed
app.post('/api/webhooks/tryon-completed', verifyWebhookSignature, (req, res) => {
  const { eventId, jobId, resultPath, completedAt } = req.body || {};
  if (!jobId || !resultPath) {
    return res.status(400).json({ error: 'Missing jobId or resultPath' });
  }

  const job = getJobDetails(jobId);
  if (!job) {
    return res.status(404).json({ error: `Unknown jobId: ${jobId}` });
  }

  if (!recordWebhookEventIfNew(eventId || req.get('X-Event-Id'), jobId)) {
    return res.json({ ok: true, duplicate: true });
  }

  const absResult = resolveWorkspaceFile(resultPath);
  if (!fs.existsSync(absResult)) {
    return res.status(400).json({ error: `Reported result file does not exist: ${resultPath}` });
  }

  markJobCompleted(jobId, resultPath, completedAt || new Date().toISOString());
  const updatedJob = enrichJobPayload(getJobDetails(jobId));
  sse.broadcast(jobId, 'job_completed', updatedJob);

  // Automatically start the next queued photo job!
  setTimeout(processNextQueuedJob, 1000);

  return res.json({ ok: true });
});

// 8. Signed Webhook: job failed
app.post('/api/webhooks/tryon-failed', verifyWebhookSignature, (req, res) => {
  const { eventId, jobId, model, errorMessage, completedAt } = req.body || {};
  if (!jobId) {
    return res.status(400).json({ error: 'Missing jobId' });
  }

  const job = getJobDetails(jobId);
  if (!job) {
    return res.status(404).json({ error: `Unknown jobId: ${jobId}` });
  }

  if (!recordWebhookEventIfNew(eventId || req.get('X-Event-Id'), jobId)) {
    return res.json({ ok: true, duplicate: true });
  }

  markJobFailed(jobId, completedAt || new Date().toISOString());
  const updatedJob = getJobDetails(jobId);
  sse.broadcast(jobId, 'job_failed', {
    ...updatedJob,
    failedModel: model || null,
    errorMessage: errorMessage || 'Pipeline execution failed',
  });

  // Automatically move on to the next queued photo job!
  setTimeout(processNextQueuedJob, 1000);

  return res.json({ ok: true });
});

// 9. SSE stream for live job updates
app.get('/api/events/:jobId', (req, res) => {
  const { jobId } = req.params;
  const job = getJobDetails(jobId);
  if (!job) {
    return res.status(404).json({ error: 'Job not found' });
  }
  return sse.addClient(jobId, res, job);
});

// Global error handler (including multer validation errors)
app.use((err, _req, res, _next) => {
  const status = err.code === 'LIMIT_FILE_SIZE' ? 413 : 400;
  return res.status(status).json({ error: err.message || 'Unexpected server error' });
});

app.listen(PORT, HOST, () => {
  console.log(`Node.js Try-On Backend listening at http://${HOST}:${PORT}`);
  console.log(`Python AI API target: ${PYTHON_API_URL}`);
  // Resume any pending queued jobs after restart
  setTimeout(processNextQueuedJob, 3000);
});
