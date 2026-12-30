import { useRef, useState } from 'react';
import {
  Upload,
  Camera,
  RefreshCw,
  Trash2,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react';
import CameraCapture from './CameraCapture';
import './PhotoUploadCard.css';

const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_SIZE_BYTES = 15 * 1024 * 1024; // 15 MB

function PoseSilhouetteSvg({ pose }) {
  if (pose === 'face') {
    return (
      <svg viewBox="0 0 120 140" className="pose-svg" aria-hidden="true">
        <ellipse cx="60" cy="54" rx="28" ry="36" />
        <path d="M22 128 C26 98, 94 98, 98 128" />
      </svg>
    );
  }
  if (pose === 'side') {
    return (
      <svg viewBox="0 0 120 220" className="pose-svg" aria-hidden="true">
        <ellipse cx="60" cy="24" rx="12" ry="15" />
        <path d="M55 39 L64 41 L68 78 L66 118 L63 162 L66 206 L52 206 L50 162 L52 118 L48 76 Z" />
        <path d="M60 50 L62 104" strokeDasharray="3 3" />
      </svg>
    );
  }
  // Front and Back full-body pose guides
  return (
    <svg viewBox="0 0 140 220" className="pose-svg" aria-hidden="true">
      <circle cx="70" cy="22" r="13" />
      <path d="M44 48 L96 48 L106 105 L96 108 L90 66 L87 116 L94 206 L78 206 L72 132 L68 132 L62 206 L46 206 L53 116 L50 66 L44 108 L34 105 Z" />
      {pose === 'back' && <line x1="70" y1="48" x2="70" y2="112" strokeDasharray="3 3" />}
    </svg>
  );
}

export default function PhotoUploadCard({
  slot,
  stepLabel,
  title,
  required,
  instructions,
  guidelines,
  photo,
  onSelectPhoto,
  onRemovePhoto,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState('');
  const [isCameraOpen, setIsCameraOpen] = useState(false);

  const validateAndAttach = (file, customPreviewUrl) => {
    setValidationError('');
    if (!file) return;

    if (!ALLOWED_TYPES.includes(file.type)) {
      setValidationError('Unsupported image type. Please upload a JPEG, PNG, or WEBP photograph.');
      return;
    }

    if (file.size > MAX_SIZE_BYTES) {
      setValidationError('File exceeds 15 MB limit. Please upload a smaller image.');
      return;
    }

    const previewUrl = customPreviewUrl || URL.createObjectURL(file);
    onSelectPhoto(slot, {
      file,
      previewUrl,
      name: file.name,
      sizeBytes: file.size,
      progress: 100,
    });
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) validateAndAttach(file);
  };

  return (
    <article className={`upload-card ${photo ? 'upload-card--filled' : ''}`}>
      <div className="upload-card__head">
        <div>
          <span className="upload-card__step">{stepLabel}</span>
          <h3 className="upload-card__title">
            {title}{' '}
            <em className={required ? 'req' : 'opt'}>
              {required ? 'Required' : 'Optional'}
            </em>
          </h3>
        </div>
        {photo && (
          <span className="upload-card__ready">
            <CheckCircle2 size={14} /> Ready
          </span>
        )}
      </div>

      <p className="upload-card__instructions">{instructions}</p>

      {/* Dropzone / Preview */}
      <div
        className={`upload-dropzone ${isDragging ? 'upload-dropzone--drag' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        {photo ? (
          <div className="upload-preview">
            <img src={photo.previewUrl} alt={`${title} preview`} />
            <div className="upload-preview__bar">
              <div>
                <strong>{photo.name}</strong>
                <span>{(photo.sizeBytes / (1024 * 1024)).toFixed(2)} MB</span>
              </div>
              <div className="upload-preview__progress">
                <div style={{ width: `${photo.progress}%` }} />
              </div>
            </div>
          </div>
        ) : (
          <div className="upload-guide">
            <PoseSilhouetteSvg pose={slot} />
            <p className="upload-guide__prompt">
              Drag & drop full-body image here, or browse below
            </p>
            <span className="upload-guide__formats">
              JPEG, PNG, WEBP · Max 15 MB
            </span>
          </div>
        )}
      </div>

      {validationError && (
        <div className="upload-error" role="alert">
          <AlertCircle size={14} />
          <span>{validationError}</span>
        </div>
      )}

      {/* Action Buttons */}
      <div className="upload-card__actions">
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          className="sr-only-input"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) validateAndAttach(file);
            e.target.value = '';
          }}
        />

        <button
          type="button"
          className="btn btn--outline upload-btn"
          onClick={() => inputRef.current?.click()}
        >
          {photo ? <RefreshCw size={14} /> : <Upload size={14} />}
          <span>{photo ? 'Replace Photo' : 'Browse Files'}</span>
        </button>

        <button
          type="button"
          className="btn btn--outline upload-btn"
          onClick={() => setIsCameraOpen(true)}
        >
          <Camera size={14} />
          <span>Camera</span>
        </button>

        {photo && (
          <button
            type="button"
            className="upload-remove-btn"
            aria-label={`Remove ${title}`}
            title="Remove photo"
            onClick={() => onRemovePhoto(slot)}
          >
            <Trash2 size={15} />
          </button>
        )}
      </div>

      {/* Guidelines */}
      <ul className="upload-guidelines">
        {guidelines.map((g) => (
          <li key={g}>{g}</li>
        ))}
      </ul>

      <CameraCapture
        isOpen={isCameraOpen}
        onClose={() => setIsCameraOpen(false)}
        poseLabel={title}
        onCapture={(file, url) => validateAndAttach(file, url)}
      />
    </article>
  );
}
