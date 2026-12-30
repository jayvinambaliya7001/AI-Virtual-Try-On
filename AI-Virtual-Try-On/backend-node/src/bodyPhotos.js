/**
 * Body-photo capture storage for the STYLE AI "Capture Body Photos" flow.
 * Ported from the UI design's standalone server into the existing Node.js backend
 * so there is a single API gateway on port 4000.
 *
 * Routes (mounted at /api/body-photos):
 *   GET    /health      -> storage status
 *   POST   /save        -> multipart: frontPhoto, rightPhoto, leftPhoto, consent=true
 *   DELETE /:id         -> delete a saved three-photo set
 *
 * Files are served from /api/body-photos/files/:photoSetId/:filename
 */
const path = require('path');
const fs = require('fs');
const fsp = require('fs/promises');
const crypto = require('crypto');
const express = require('express');
const multer = require('multer');

const BASE_DIR = path.resolve(__dirname, '..', '..');
const BODY_PHOTOS_DIR = path.join(BASE_DIR, 'uploads', 'body-photos');
fs.mkdirSync(BODY_PHOTOS_DIR, { recursive: true });

const ALLOWED_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_FILE_SIZE = 15 * 1024 * 1024; // 15 MB per photo

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_SIZE, files: 3 },
  fileFilter: (_req, file, cb) => {
    if (!ALLOWED_MIMES.has((file.mimetype || '').toLowerCase())) {
      cb(new Error('Invalid file type. Only JPEG, PNG, and WEBP photographs are supported.'));
      return;
    }
    cb(null, true);
  },
});

const bodyPhotoUpload = upload.fields([
  { name: 'frontPhoto', maxCount: 1 },
  { name: 'rightPhoto', maxCount: 1 },
  { name: 'leftPhoto', maxCount: 1 },
]);

const router = express.Router();

router.get('/health', (_req, res) => {
  res.json({ ok: true, mode: 'three-photo-storage' });
});

router.post('/save', (req, res, next) => {
  bodyPhotoUpload(req, res, (err) => {
    if (err) {
      const status = err.code === 'LIMIT_FILE_SIZE' ? 413 : 400;
      return res.status(status).json({ error: err.message || 'Body photo upload failed.' });
    }
    return next();
  });
}, async (req, res) => {
  try {
    const files = req.files || {};
    const frontFile = files.frontPhoto?.[0];
    const rightFile = files.rightPhoto?.[0];
    const leftFile = files.leftPhoto?.[0];
    const consent = req.body?.consent === 'true' || req.body?.consent === true;

    if (!consent) {
      return res.status(400).json({
        error: 'Photo consent is required before saving body photographs.',
      });
    }
    if (!frontFile) {
      return res.status(400).json({
        error: 'Front photograph is required.',
      });
    }

    const photoSetId = `photos_${crypto.randomUUID().slice(0, 12)}`;
    const photoSetDir = path.join(BODY_PHOTOS_DIR, photoSetId);
    await fsp.mkdir(photoSetDir, { recursive: true });

    const views = {};
    const uploadedEntries = [['front', frontFile]];
    if (rightFile) uploadedEntries.push(['right', rightFile]);
    if (leftFile) uploadedEntries.push(['left', leftFile]);
    for (const [key, file] of uploadedEntries) {
      const ext =
        file.mimetype === 'image/png' ? 'png' : file.mimetype === 'image/webp' ? 'webp' : 'jpg';
      const filename = `${key}.${ext}`;
      await fsp.writeFile(path.join(photoSetDir, filename), file.buffer);
      views[key] = `/api/body-photos/files/${photoSetId}/${filename}`;
    }

    return res.json({
      photoSetId,
      views,
      capturedAt: new Date().toISOString(),
    });
  } catch (error) {
    console.error('Body photo save failed:', error);
    return res.status(500).json({
      error: error.message || 'Failed to save body photographs.',
    });
  }
});

router.delete('/:id', async (req, res) => {
  try {
    if (!/^photos_[a-z0-9-]+$/i.test(req.params.id)) {
      return res.status(400).json({ error: 'Invalid body photo set identifier.' });
    }
    await fsp.rm(path.join(BODY_PHOTOS_DIR, req.params.id), { recursive: true, force: true });
    return res.json({ ok: true, deletedPhotoSet: req.params.id });
  } catch (error) {
    return res.status(500).json({
      error: error.message || 'Failed to delete body photographs.',
    });
  }
});

module.exports = { router, BODY_PHOTOS_DIR };
