/**
 * Avatar state endpoints consumed by the STYLE AI frontend (src/services/avatarService.js).
 * The UI keeps the 3D avatar itself client-side (Three.js GLB from /models/*.glb) and calls
 * these routes for health, proportion customization and cleanup.
 *
 * Routes (mounted at /api/avatar):
 *   GET    /health             -> readiness + mode (no external provider configured)
 *   POST   /:id/customize      -> persist measurements / skin tone for a personal avatar
 *   DELETE /:id/photos         -> remove stored body photos for an avatar
 *   DELETE /:id                -> remove stored avatar record + photos
 */
const path = require('path');
const fs = require('fs');
const fsp = require('fs/promises');
const express = require('express');

const BASE_DIR = path.resolve(__dirname, '..', '..');
const AVATAR_DIR = path.join(BASE_DIR, 'uploads', 'avatars');
fs.mkdirSync(AVATAR_DIR, { recursive: true });

const ID_PATTERN = /^[a-zA-Z0-9_-]{1,80}$/;
const EXTERNAL_PROVIDER = String(process.env.AVATAR_PROVIDER || 'local-silhouette').toLowerCase();

const router = express.Router();

function avatarRecordPath(id) {
  return path.join(AVATAR_DIR, `${id}.json`);
}

function avatarPhotosDir(id) {
  return path.join(AVATAR_DIR, `${id}-photos`);
}

router.get('/health', (_req, res) => {
  res.json({
    ok: true,
    service: 'node-backend-avatar',
    mode: EXTERNAL_PROVIDER === 'external' ? 'external' : 'local-silhouette',
    externalProviderConfigured: EXTERNAL_PROVIDER === 'external' && Boolean(process.env.AVATAR_API_URL),
  });
});

router.post('/:id/customize', async (req, res) => {
  const { id } = req.params;
  if (!ID_PATTERN.test(id)) {
    return res.status(400).json({ error: 'Invalid avatar identifier.' });
  }
  const { measurements, skinToneHex } = req.body || {};
  if (!measurements || typeof measurements !== 'object') {
    return res.status(400).json({ error: 'measurements object is required.' });
  }
  try {
    const record = {
      avatarId: id,
      measurements,
      skinToneHex: typeof skinToneHex === 'string' ? skinToneHex : null,
      updatedAt: new Date().toISOString(),
    };
    await fsp.writeFile(avatarRecordPath(id), JSON.stringify(record, null, 2), 'utf-8');
    return res.json({ ok: true, ...record });
  } catch (error) {
    return res.status(500).json({ error: error.message || 'Failed to update avatar proportions.' });
  }
});

router.delete('/:id/photos', async (req, res) => {
  const { id } = req.params;
  if (!ID_PATTERN.test(id)) {
    return res.status(400).json({ error: 'Invalid avatar identifier.' });
  }
  try {
    await fsp.rm(avatarPhotosDir(id), { recursive: true, force: true });
    return res.json({ ok: true, avatarId: id, deletedPhotos: true });
  } catch (error) {
    return res.status(500).json({ error: error.message || 'Failed to delete uploaded photos.' });
  }
});

router.delete('/:id', async (req, res) => {
  const { id } = req.params;
  if (!ID_PATTERN.test(id)) {
    return res.status(400).json({ error: 'Invalid avatar identifier.' });
  }
  try {
    await fsp.rm(avatarRecordPath(id), { force: true });
    await fsp.rm(avatarPhotosDir(id), { recursive: true, force: true });
    return res.json({ ok: true, avatarId: id, deleted: true });
  } catch (error) {
    return res.status(500).json({ error: error.message || 'Failed to delete personal avatar.' });
  }
});

module.exports = router;
