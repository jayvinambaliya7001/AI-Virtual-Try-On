import { useState } from 'react';
import {
  ShieldCheck,
  Trash2,
  AlertTriangle,
  Info,
  Save,
} from 'lucide-react';
import SmartBodyScanner from './SmartBodyScanner';
import { useAvatar } from '../context/useAvatar';
import { useStore } from '../context/useStore';
import {
  deleteSavedBodyPhotos,
  saveBodyPhotos,
} from '../services/bodyPhotoService';
import './AvatarCreationWizard.css';

export default function AvatarCreationWizard() {
  const {
    photos,
    setPhotoSlot,
    removePhotoSlot,
    clearAllPhotos,
    consent,
    setConsent,
  } = useAvatar();
  const { showToast } = useStore();
  const [errorBanner, setErrorBanner] = useState('');
  const [isSaving, setIsSaving] = useState(false);

  const hasAnyPhoto = Boolean(photos.front);
  const hasFrontPhoto = Boolean(photos.front?.file);

  const handleSave = async () => {
    setErrorBanner('');
    if (!hasFrontPhoto) {
      setErrorBanner('Please capture and confirm your front photograph.');
      return;
    }
    if (!consent) {
      setErrorBanner('Please accept the photo consent before saving your body photographs.');
      return;
    }

    setIsSaving(true);
    try {
      const result = await saveBodyPhotos({
        frontPhoto: photos.front.file,
        consent: true,
      });
      localStorage.setItem(
        'styleai_body_photos_v1',
        JSON.stringify({
          photoSetId: result.photoSetId,
          capturedAt: result.capturedAt,
          views: result.views,
        })
      );
      showToast('Front body photograph saved to your profile.');
    } catch (error) {
      setErrorBanner(error.message || 'Your body photographs could not be saved.');
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div className="wizard-wrap">
      <div className="wizard-pipeline-notice wizard-pipeline-notice--local">
        <Info size={17} />
        <div>
          <strong>Front-Photo Body Capture</strong>
          <span>
            This experience captures one actual front photograph.
            No 3D avatar model is generated.
          </span>
        </div>
      </div>

      <SmartBodyScanner
        photos={photos}
        consent={consent}
        onConsentChange={setConsent}
        onSelectPhoto={setPhotoSlot}
        onRemovePhoto={removePhotoSlot}
      />

      <div className="wizard-submit-box">
        <div className="wizard-privacy">
          <div className="wizard-privacy__info">
            <ShieldCheck size={18} />
            <div>
              <strong>Private Body Photo Storage</strong>
              <p>
                Your confirmed front photograph is saved only with your consent.
                They may later be used for body measurement estimation and size recommendations.
              </p>
            </div>
          </div>
        </div>

        {errorBanner && (
          <div className="wizard-error-banner" role="alert">
            <AlertTriangle size={16} />
            <span>{errorBanner}</span>
          </div>
        )}

        <div className="wizard-actions-row">
          {hasAnyPhoto && (
            <button
              type="button"
              className="btn btn--outline wizard-clear-btn"
              onClick={async () => {
                await clearAllPhotos();
                try {
                  const saved = JSON.parse(localStorage.getItem('styleai_body_photos_v1') || '{}');
                  if (saved.photoSetId) await deleteSavedBodyPhotos(saved.photoSetId);
                } catch {
                  // Local cleanup remains complete if the server record is unavailable.
                }
                localStorage.removeItem('styleai_body_photos_v1');
                showToast('All captured photographs deleted.');
              }}
            >
              <Trash2 size={15} />
              <span>Delete All Photos</span>
            </button>
          )}

          {hasFrontPhoto && (
            <button
              type="button"
              className="btn btn--gold wizard-generate-btn"
              onClick={handleSave}
              disabled={isSaving}
            >
              <Save size={16} />
              <span>{isSaving ? 'SAVING PHOTOS...' : 'SAVE MY PHOTOS'}</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
