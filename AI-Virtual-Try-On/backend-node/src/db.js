const path = require('path');
const fs = require('fs');
const crypto = require('crypto');
const { DatabaseSync } = require('node:sqlite');

const BASE_DIR = path.resolve(__dirname, '..', '..');
const DB_DIR = path.join(BASE_DIR, 'database');
const OUTPUTS_DIR = path.join(BASE_DIR, 'outputs');
fs.mkdirSync(DB_DIR, { recursive: true });

const DB_PATH = path.join(DB_DIR, 'tryon.db');
const db = new DatabaseSync(DB_PATH);

const PIPELINE_MODELS = [
  'YOLOv8',
  'DWPose',
  'SCHP',
  'DensePose',
  'Leffa',
  'Real-ESRGAN',
  'GFPGAN',
  'OpenCV-Enhance',
  'Studio-Background',
];

function initDatabase() {
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    PRAGMA temp_store = MEMORY;
    PRAGMA busy_timeout = 5000;
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS users (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      name TEXT NOT NULL,
      email TEXT NOT NULL UNIQUE,
      password_hash TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS jobs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      job_id TEXT NOT NULL UNIQUE,
      person_image TEXT NOT NULL,
      clothing_image TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'pending',
      created_at TEXT NOT NULL,
      completed_at TEXT
    );

    CREATE TABLE IF NOT EXISTS model_executions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      job_id TEXT NOT NULL,
      model_name TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'waiting',
      started_at TEXT,
      completed_at TEXT,
      duration REAL,
      output_path TEXT,
      error_message TEXT,
      UNIQUE(job_id, model_name),
      FOREIGN KEY(job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS results (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      job_id TEXT NOT NULL UNIQUE,
      result_path TEXT NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY(job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS webhook_events (
      event_id TEXT PRIMARY KEY,
      job_id TEXT NOT NULL,
      received_at TEXT NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_model_executions_job_id ON model_executions(job_id);
    CREATE INDEX IF NOT EXISTS idx_webhook_events_job_id ON webhook_events(job_id);
  `);

  // Seed default user ONLY when explicitly configured via environment variables (no hardcoded passwords).
  const userCount = db.prepare('SELECT COUNT(*) AS cnt FROM users').get().cnt;
  const seedEmail = (process.env.DEFAULT_USER_EMAIL || '').trim();
  const seedPassword = process.env.DEFAULT_USER_PASSWORD || '';
  if (userCount === 0 && seedEmail && seedPassword) {
    const salt = crypto.randomBytes(16).toString('hex');
    const derived = crypto.scryptSync(seedPassword, salt, 64).toString('hex');
    const passwordHash = `scrypt:${salt}:${derived}`;
    db.prepare('INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)').run(
      'Local User',
      seedEmail,
      passwordHash
    );
  }

  // Safe migration for batch queue garment_category column
  try {
    db.exec("ALTER TABLE jobs ADD COLUMN garment_category TEXT NOT NULL DEFAULT 'upper_body'");
  } catch {
    // Column already exists
  }

  // Safe reversible migration for soft-delete Undo functionality
  try {
    db.exec('ALTER TABLE jobs ADD COLUMN deleted_at TEXT DEFAULT NULL');
  } catch {
    // Column already exists
  }
  db.exec('CREATE INDEX IF NOT EXISTS idx_jobs_deleted_at ON jobs(deleted_at)');

  // Safe backfill: make sure every job has a model_executions row for every PIPELINE_MODELS entry.
  // This adds the new 9th 'Studio-Background' stage to jobs created before it existed so
  // signed webhooks (stage_update / job_completed) and the UI timeline stay consistent.
  try {
    const jobs = db.prepare('SELECT job_id, status, completed_at FROM jobs').all();
    const getRows = db.prepare('SELECT model_name FROM model_executions WHERE job_id = ?');
    const insertMissing = db.prepare(
      `INSERT OR IGNORE INTO model_executions
         (job_id, model_name, status, started_at, completed_at, duration, output_path, error_message)
       VALUES (?, ?, ?, NULL, ?, NULL, ?, ?)`
    );
    for (const job of jobs) {
      const have = new Set(getRows.all(job.job_id).map((r) => r.model_name));
      for (const modelName of PIPELINE_MODELS) {
        if (have.has(modelName)) continue;
        if (modelName === 'Studio-Background' && job.status === 'completed') {
          const finalAbs = path.join(OUTPUTS_DIR, job.job_id, '09_studio_final.png');
          const legacyAbs = path.join(OUTPUTS_DIR, job.job_id, 'studio_final.png');
          if (fs.existsSync(finalAbs)) {
            insertMissing.run(job.job_id, modelName, 'completed', job.completed_at || null, `outputs/${job.job_id}/09_studio_final.png`, null);
          } else if (fs.existsSync(legacyAbs)) {
            insertMissing.run(job.job_id, modelName, 'completed', job.completed_at || null, `outputs/${job.job_id}/studio_final.png`, null);
          } else {
            insertMissing.run(
              job.job_id,
              modelName,
              'skipped',
              job.completed_at || null,
              null,
              'Legacy job completed before automatic studio background stage was enabled.'
            );
          }
          continue;
        }
        if (job.status === 'failed') {
          insertMissing.run(
            job.job_id,
            modelName,
            'skipped',
            job.completed_at || null,
            null,
            'Skipped: job ended before this stage was introduced.'
          );
          continue;
        }
        // queued / pending / stale running jobs get a waiting row (stale cleanup below handles running jobs)
        insertMissing.run(job.job_id, modelName, 'waiting', null, null, null);
      }
    }
  } catch (err) {
    console.warn('[DB] Stage backfill migration skipped:', err.message);
  }

  // Mark stale 'running' jobs left over from previous server restarts as failed
  const nowIso = new Date().toISOString();
  db.prepare(
    "UPDATE model_executions SET status = 'failed', completed_at = COALESCE(completed_at, ?), error_message = COALESCE(error_message, 'Server restarted before stage completed.') WHERE status IN ('running', 'waiting') AND job_id IN (SELECT job_id FROM jobs WHERE status = 'running')"
  ).run(nowIso);
  db.prepare("UPDATE jobs SET status = 'failed', completed_at = ? WHERE status = 'running'").run(nowIso);
}

function getActiveJob() {
  return db.prepare("SELECT * FROM jobs WHERE status = 'running' ORDER BY id DESC LIMIT 1").get() || null;
}

function generateNextJobId() {
  const row = db.prepare('SELECT COALESCE(MAX(id), 0) AS max_id FROM jobs').get();
  const num = 1001 + Number(row.max_id || 0);
  return `TRYON-${num}`;
}

function createJob(jobId, personImage, clothingImage, createdAt, status = 'running', garmentCategory = 'upper_body') {
  db.prepare(
    'INSERT INTO jobs (job_id, person_image, clothing_image, garment_category, status, created_at) VALUES (?, ?, ?, ?, ?, ?)'
  ).run(jobId, personImage, clothingImage, garmentCategory || 'upper_body', status, createdAt);

  const insertStage = db.prepare(
    'INSERT INTO model_executions (job_id, model_name, status) VALUES (?, ?, ?)'
  );
  for (const modelName of PIPELINE_MODELS) {
    insertStage.run(jobId, modelName, 'waiting');
  }
}

function getNextQueuedJob() {
  return db.prepare("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id ASC LIMIT 1").get() || null;
}

function markJobRunning(jobId) {
  db.prepare("UPDATE jobs SET status = 'running' WHERE job_id = ?").run(jobId);
}

function cancelQueuedJob(jobId, completedAt) {
  const res = db
    .prepare("UPDATE jobs SET status = 'failed', completed_at = ? WHERE job_id = ? AND status = 'queued'")
    .run(completedAt, jobId);
  if (res.changes > 0) {
    db.prepare(
      "UPDATE model_executions SET status = 'skipped', error_message = 'Cancelled while queued.' WHERE job_id = ?"
    ).run(jobId);
    return true;
  }
  return false;
}

function getQueueSummary() {
  return db
    .prepare(
      `SELECT j.*, r.result_path
       FROM jobs j
       LEFT JOIN results r ON r.job_id = j.job_id
       WHERE j.status IN ('running', 'queued')
       ORDER BY CASE WHEN j.status = 'running' THEN 0 ELSE 1 END, j.id ASC`
    )
    .all();
}

function resetJobForRetry(jobId, status = 'queued') {
  db.prepare('UPDATE jobs SET status = ?, completed_at = NULL WHERE job_id = ?').run(status, jobId);
  db.prepare(
    "UPDATE model_executions SET status = 'waiting', started_at = NULL, completed_at = NULL, duration = NULL, output_path = NULL, error_message = NULL WHERE job_id = ?"
  ).run(jobId);
  db.prepare('DELETE FROM results WHERE job_id = ?').run(jobId);
}

function recordWebhookEventIfNew(eventId, jobId) {
  if (!eventId) return true;
  const existing = db.prepare('SELECT event_id FROM webhook_events WHERE event_id = ?').get(eventId);
  if (existing) {
    return false;
  }
  db.prepare('INSERT INTO webhook_events (event_id, job_id, received_at) VALUES (?, ?, ?)').run(
    eventId,
    jobId,
    new Date().toISOString()
  );
  return true;
}

function updateModelExecution(jobId, modelName, fields) {
  const existing = db
    .prepare('SELECT id FROM model_executions WHERE job_id = ? AND model_name = ?')
    .get(jobId, modelName);
  if (!existing) return false;

  db.prepare(`
    UPDATE model_executions
    SET status = COALESCE(?, status),
        started_at = COALESCE(?, started_at),
        completed_at = COALESCE(?, completed_at),
        duration = COALESCE(?, duration),
        output_path = COALESCE(?, output_path),
        error_message = COALESCE(?, error_message)
    WHERE job_id = ? AND model_name = ?
  `).run(
    fields.status ?? null,
    fields.startedAt ?? null,
    fields.completedAt ?? null,
    fields.duration ?? null,
    fields.outputPath ?? null,
    fields.errorMessage ?? null,
    jobId,
    modelName
  );
  return true;
}

function markJobCompleted(jobId, resultPath, completedAt) {
  db.prepare("UPDATE jobs SET status = 'completed', completed_at = ? WHERE job_id = ?").run(
    completedAt,
    jobId
  );
  db.prepare(
    `INSERT INTO results (job_id, result_path, created_at)
     VALUES (?, ?, ?)
     ON CONFLICT(job_id) DO UPDATE SET result_path = excluded.result_path, created_at = excluded.created_at`
  ).run(jobId, resultPath, completedAt);
}

function markJobFailed(jobId, completedAt) {
  db.prepare("UPDATE jobs SET status = 'failed', completed_at = ? WHERE job_id = ?").run(
    completedAt,
    jobId
  );
}

function getJobDetails(jobId) {
  const job = db.prepare('SELECT * FROM jobs WHERE job_id = ?').get(jobId);
  if (!job) return null;

  const executions = db
    .prepare('SELECT * FROM model_executions WHERE job_id = ? ORDER BY id ASC')
    .all(jobId);

  const result = db.prepare('SELECT * FROM results WHERE job_id = ?').get(jobId) || null;

  return {
    ...job,
    model_executions: executions,
    result,
  };
}

function getJobHistory(limit = 30) {
  return db
    .prepare(
      `SELECT j.*, r.result_path
       FROM jobs j
       LEFT JOIN results r ON r.job_id = j.job_id
       WHERE j.deleted_at IS NULL
       ORDER BY j.id DESC
       LIMIT ?`
    )
    .all(limit);
}

function getJobHistoryPaginated({ page = 1, limit = 20, search = '', status = '' } = {}) {
  const safeLimit = Math.max(1, Math.min(100, Number(limit) || 20));
  const safePage = Math.max(1, Number(page) || 1);
  const offset = (safePage - 1) * safeLimit;

  const clauses = ['j.deleted_at IS NULL'];
  const params = [];

  if (status && ['queued', 'running', 'completed', 'failed'].includes(status)) {
    clauses.push('j.status = ?');
    params.push(status);
  }
  if (search && String(search).trim()) {
    clauses.push('(j.job_id LIKE ? OR j.garment_category LIKE ?)');
    const q = `%${String(search).trim()}%`;
    params.push(q, q);
  }

  const whereSql = `WHERE ${clauses.join(' AND ')}`;
  const total = db.prepare(`SELECT COUNT(*) AS cnt FROM jobs j ${whereSql}`).get(...params).cnt;
  const jobs = db
    .prepare(
      `SELECT j.*, r.result_path
       FROM jobs j
       LEFT JOIN results r ON r.job_id = j.job_id
       ${whereSql}
       ORDER BY j.id DESC
       LIMIT ? OFFSET ?`
    )
    .all(...params, safeLimit, offset);

  const totalPages = Math.max(1, Math.ceil(total / safeLimit));
  return {
    jobs,
    pagination: {
      page: safePage,
      limit: safeLimit,
      total,
      totalPages,
      hasNext: safePage < totalPages,
      hasPrev: safePage > 1,
    },
  };
}

function softDeleteJob(jobId) {
  const res = db
    .prepare('UPDATE jobs SET deleted_at = ? WHERE job_id = ? AND deleted_at IS NULL')
    .run(new Date().toISOString(), jobId);
  return res.changes > 0;
}

function restoreJob(jobId) {
  const res = db
    .prepare('UPDATE jobs SET deleted_at = NULL WHERE job_id = ? AND deleted_at IS NOT NULL')
    .run(jobId);
  return res.changes > 0;
}

module.exports = {
  BASE_DIR,
  DB_PATH,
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
};
