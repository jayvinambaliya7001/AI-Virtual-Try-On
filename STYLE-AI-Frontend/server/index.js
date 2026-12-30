import express from 'express';
import cors from 'cors';
import multer from 'multer';
import dotenv from 'dotenv';
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const STORAGE_DIR = path.join(__dirname, 'storage');
const BODY_PHOTOS_DIR = path.join(STORAGE_DIR, 'body-photos');

await fs.mkdir(BODY_PHOTOS_DIR, { recursive: true });

const app = express();
const PORT = Number(process.env.PORT) || 4000;

app.use(cors());
app.use(express.json());
app.use('/api/body-photos/files', express.static(BODY_PHOTOS_DIR));

const ALLOWED_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (!ALLOWED_MIMES.has(file.mimetype)) {
      cb(new Error('Invalid file type. Only JPEG, PNG, and WEBP photographs are supported.'));
      return;
    }
    cb(null, true);
  },
});

const bodyPhotoUpload = upload.fields([
  { name: 'frontPhoto', maxCount: 1 },
]);

app.get('/api/body-photos/health', (_req, res) => {
  res.json({ ok: true, mode: 'front-photo-storage' });
});

app.post('/api/body-photos/save', bodyPhotoUpload, async (req, res) => {
  try {
    const files = req.files || {};
    const frontFile = files.frontPhoto?.[0];
    const consent = req.body?.consent === 'true' || req.body?.consent === true;

    if (!consent) {
      return res.status(400).json({
        error: 'Photo consent is required before saving body photographs.',
      });
    }
    if (!frontFile) {
      return res.status(400).json({
        error: 'A front photograph is required.',
      });
    }

    const photoSetId = `photos_${crypto.randomUUID().slice(0, 12)}`;
    const photoSetDir = path.join(BODY_PHOTOS_DIR, photoSetId);
    await fs.mkdir(photoSetDir, { recursive: true });

    const ext =
      frontFile.mimetype === 'image/png'
        ? 'png'
        : frontFile.mimetype === 'image/webp'
          ? 'webp'
          : 'jpg';
    const filename = `front.${ext}`;
    await fs.writeFile(path.join(photoSetDir, filename), frontFile.buffer);
    const views = {
      front: `/api/body-photos/files/${photoSetId}/${filename}`,
    };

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

app.delete('/api/body-photos/:id', async (req, res) => {
  try {
    if (!/^photos_[a-z0-9-]+$/i.test(req.params.id)) {
      return res.status(400).json({ error: 'Invalid body photo set identifier.' });
    }
    await fs.rm(path.join(BODY_PHOTOS_DIR, req.params.id), {
      recursive: true,
      force: true,
    });
    return res.json({ ok: true, deletedPhotoSet: req.params.id });
  } catch (error) {
    return res.status(500).json({
      error: error.message || 'Failed to delete body photographs.',
    });
  }
});

app.listen(PORT, '127.0.0.1', () => {
  console.log(`STYLE AI Body Photo Server listening on http://127.0.0.1:${PORT}`);
});
