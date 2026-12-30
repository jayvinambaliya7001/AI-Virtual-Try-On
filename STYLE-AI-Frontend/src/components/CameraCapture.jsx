import { useEffect, useRef, useState } from 'react';
import { Camera, X, RotateCcw, Check } from 'lucide-react';
import './CameraCapture.css';

export default function CameraCapture({ isOpen, onClose, poseLabel, onCapture }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  const [errorMsg, setErrorMsg] = useState('');
  const [capturedUrl, setCapturedUrl] = useState('');
  const [capturedFile, setCapturedFile] = useState(null);

  useEffect(() => {
    if (!isOpen) return;
    let active = true;

    async function startCamera() {
      setErrorMsg('');
      setCapturedUrl('');
      setCapturedFile(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setErrorMsg('Camera capture is not supported in this browser. Please upload a file instead.');
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: 1080 }, height: { ideal: 1440 } },
          audio: false,
        });
        if (!active) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch {
        setErrorMsg('Camera access was declined or no camera was detected. You can upload a photo from your device.');
      }
    }

    startCamera();

    return () => {
      active = false;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
  }, [isOpen]);

  if (!isOpen) return null;

  const handleSnap = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    canvas.width = video.videoWidth || 720;
    canvas.height = video.videoHeight || 960;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `capture-${Date.now()}.jpg`, {
          type: 'image/jpeg',
        });
        const url = URL.createObjectURL(blob);
        setCapturedUrl(url);
        setCapturedFile(file);
      },
      'image/jpeg',
      0.92
    );
  };

  const handleConfirm = () => {
    if (!capturedFile) return;
    onCapture(capturedFile, capturedUrl);
    onClose();
  };

  return (
    <div className="luxury-modal-backdrop" onClick={onClose}>
      <div
        className="camera-modal"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label={`Capture ${poseLabel}`}
      >
        <div className="camera-modal__head">
          <div className="camera-modal__title">
            <Camera size={17} />
            <span>Capture · {poseLabel}</span>
          </div>
          <button type="button" onClick={onClose} aria-label="Close camera">
            <X size={18} />
          </button>
        </div>

        <div className="camera-modal__viewport">
          {errorMsg ? (
            <div className="camera-modal__error">
              <p>{errorMsg}</p>
            </div>
          ) : capturedUrl ? (
            <img src={capturedUrl} alt="Captured pose preview" className="camera-modal__preview" />
          ) : (
            <video ref={videoRef} autoPlay playsInline muted className="camera-modal__video" />
          )}
          <canvas ref={canvasRef} style={{ display: 'none' }} />
        </div>

        <div className="camera-modal__foot">
          {capturedUrl ? (
            <>
              <button
                type="button"
                className="btn btn--outline"
                onClick={() => {
                  URL.revokeObjectURL(capturedUrl);
                  setCapturedUrl('');
                  setCapturedFile(null);
                }}
              >
                <RotateCcw size={15} />
                <span>Retake</span>
              </button>
              <button type="button" className="btn btn--gold" onClick={handleConfirm}>
                <Check size={15} />
                <span>Use Photo</span>
              </button>
            </>
          ) : (
            <button
              type="button"
              className="btn btn--gold"
              disabled={Boolean(errorMsg)}
              onClick={handleSnap}
            >
              <Camera size={15} />
              <span>Capture Pose</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
