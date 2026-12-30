/* ==========================================================================
   STYLE AI — Personal 3D Avatar API Service
   ========================================================================== */

export async function checkAvatarBackendHealth() {
  const res = await fetch('/api/avatar/health');
  if (!res.ok) {
    throw new Error(`Avatar backend unavailable (${res.status})`);
  }
  return res.json();
}

export async function customizePersonalAvatar(avatarId, measurements, skinToneHex) {
  const res = await fetch(`/api/avatar/${encodeURIComponent(avatarId)}/customize`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ measurements, skinToneHex }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || 'Failed to update avatar proportions.');
  }
  return data;
}

export async function deleteUploadedPhotos(avatarId) {
  const res = await fetch(`/api/avatar/${encodeURIComponent(avatarId)}/photos`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.error || 'Failed to delete uploaded photos.');
  }
  return res.json();
}

export async function deletePersonalAvatar(avatarId) {
  const res = await fetch(`/api/avatar/${encodeURIComponent(avatarId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.error || 'Failed to delete personal avatar.');
  }
  return res.json();
}
