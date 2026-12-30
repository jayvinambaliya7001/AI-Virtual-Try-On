export async function saveBodyPhotos({
  frontPhoto,
  consent,
}) {
  const formData = new FormData();
  formData.append('frontPhoto', frontPhoto);
  formData.append('consent', String(consent));

  const response = await fetch('/api/body-photos/save', {
    method: 'POST',
    body: formData,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || 'Unable to save body photographs.');
  }
  return data;
}

export async function deleteSavedBodyPhotos(photoSetId) {
  const response = await fetch(`/api/body-photos/${encodeURIComponent(photoSetId)}`, {
    method: 'DELETE',
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || 'Unable to delete saved body photographs.');
  }
}
