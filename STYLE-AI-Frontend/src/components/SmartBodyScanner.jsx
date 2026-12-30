import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  CheckCircle2,
  RotateCcw,
  ShieldCheck,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import './SmartBodyScanner.css';

const STAGES = [
  {
    key: 'front',
    label: 'FRONT PHOTO',
    instruction: 'STAND FULLY IN THE CAMERA FRAME',
    detail: 'Face the camera, stand straight, and keep your head, shoulders, hips, knees, and feet visible.',
    success: 'FULL BODY PHOTO CAPTURED SUCCESSFULLY!',
    voice: 'Please stand straight, face the camera, and keep your full body visible.',
    voiceHi: 'कृपया कैमरे की ओर सीधा खड़े हों और अपना पूरा शरीर दिखाई दें।',
  },
];

const REQUIRED_LANDMARKS = [0, 7, 8, 11, 12, 23, 24, 25, 26, 27, 28];
const CORE_LANDMARKS = [0, 11, 12, 23, 24, 25, 26, 27, 28];
const VISIBILITY_THRESHOLD = 0.28;

function getStageVoice(stageKey, voiceLanguage) {
  return voiceLanguage === 'hi-IN'
    ? STAGES.find((item) => item.key === stageKey)?.voiceHi
    : STAGES.find((item) => item.key === stageKey)?.voice;
}

function visible(point, threshold = VISIBILITY_THRESHOLD) {
  return Boolean(point && (point.visibility ?? 1) >= threshold);
}

function analyzePose(landmarks) {
  if (!landmarks || !CORE_LANDMARKS.every((index) => visible(landmarks[index]))) {
    return {
      score: 0,
      instruction: 'FULL BODY NOT DETECTED. Move into the camera frame.',
      aligned: false,
    };
  }

  const [
    nose,
    leftEar,
    rightEar,
    leftShoulder,
    rightShoulder,
    leftHip,
    rightHip,
    leftKnee,
    rightKnee,
    leftAnkle,
    rightAnkle,
  ] = REQUIRED_LANDMARKS.map((index) => landmarks[index]);

  const shoulderMid = { x: (leftShoulder.x + rightShoulder.x) / 2, y: (leftShoulder.y + rightShoulder.y) / 2 };
  const hipMid = { x: (leftHip.x + rightHip.x) / 2, y: (leftHip.y + rightHip.y) / 2 };
  const bodyMid = (shoulderMid.x + hipMid.x) / 2;
  const shoulderWidth = Math.abs(leftShoulder.x - rightShoulder.x);
  const hipWidth = Math.abs(leftHip.x - rightHip.x);
  const shoulderLevel = Math.abs(leftShoulder.y - rightShoulder.y);
  const hipLevel = Math.abs(leftHip.y - rightHip.y);
  const allBodyPoints = [
    nose, leftEar, rightEar, leftShoulder, rightShoulder,
    leftHip, rightHip, leftKnee, rightKnee, leftAnkle, rightAnkle,
  ];
  const bodyTop = Math.min(...allBodyPoints.map((point) => point.y));
  const bodyBottom = Math.max(...allBodyPoints.map((point) => point.y));
  const bodyLeft = Math.min(...allBodyPoints.map((point) => point.x));
  const bodyRight = Math.max(...allBodyPoints.map((point) => point.x));
  const headInFrame = bodyTop > 0.015 && bodyTop < 0.35;
  const feetInFrame = bodyBottom < 0.985;
  const bodyInFrame = bodyLeft > 0.015 && bodyRight < 0.985;
  const centered = Math.abs(bodyMid - 0.5) < 0.14;
  const shouldersLevel = shoulderLevel < 0.09;
  const hipsLevel = hipLevel < 0.10;
  const kneesVisible = visible(leftKnee) && visible(rightKnee);
  const anklesVisible = visible(leftAnkle) && visible(rightAnkle);

  const frontFacing =
    shoulderWidth > 0.10 &&
    hipWidth > 0.06 &&
    Math.abs(nose.x - bodyMid) < 0.16 &&
    shoulderLevel < 0.09 &&
    hipLevel < 0.10;
  const orientationPass = frontFacing;
  const orientationHint = orientationPass
    ? 'Orientation confirmed.'
    : 'Face the camera, square your shoulders, and stand straight.';

  const checks = [
    { weight: 20, pass: headInFrame, hint: 'PLEASE STEP BACK SLIGHTLY.' },
    { weight: 15, pass: centered, hint: 'MOVE TO THE CENTER.' },
    { weight: 10, pass: shouldersLevel && hipsLevel, hint: 'Please stand straight and level your shoulders.' },
    { weight: 20, pass: orientationPass, hint: orientationHint },
    { weight: 20, pass: kneesVisible && anklesVisible, hint: 'PLEASE KEEP YOUR FEET VISIBLE.' },
    { weight: 15, pass: feetInFrame && bodyInFrame, hint: 'PLEASE STEP BACK SLIGHTLY.' },
  ];

  const failed = checks.find((check) => !check.pass);

  return {
    instruction: failed?.hint || 'FULL BODY DETECTED — HOLD STILL.',
    aligned:
      headInFrame &&
      feetInFrame &&
      bodyInFrame &&
      centered &&
      orientationPass &&
      kneesVisible &&
      anklesVisible,
    bbox: { left: bodyLeft, top: bodyTop, right: bodyRight, bottom: bodyBottom },
  };
}

export default function SmartBodyScanner({
  photos,
  consent,
  onConsentChange,
  onSelectPhoto,
  onRemovePhoto,
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const landmarkerRef = useRef(null);
  const animationRef = useRef(null);
  const stableSinceRef = useRef(null);
  const poseBaselineRef = useRef(null);
  const countdownStartedRef = useRef(false);
  const captureRef = useRef(null);
  const captureInProgressRef = useRef(false);
  const photoSavedRef = useRef(false);
  const speechSynthRef = useRef(null);

  const [activeStage, setActiveStage] = useState(0);
  const [cameraError, setCameraError] = useState('');
  const [cameraReady, setCameraReady] = useState(false);
  const [poseReady, setPoseReady] = useState(false);
  const [isAligned, setIsAligned] = useState(false);
  const [instruction, setInstruction] = useState('Starting camera...');
  const [countdown, setCountdown] = useState(null);
  const [capturePreview, setCapturePreview] = useState(null);
  const [manualWarning, setManualWarning] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [voiceLanguage, setVoiceLanguage] = useState('en-IN');
  const [voiceStatus, setVoiceStatus] = useState(() =>
    typeof window === 'undefined' || !window.speechSynthesis
      ? 'Speech synthesis is not supported by this browser.'
      : 'Checking voice availability...'
  );
  const [previewView, setPreviewView] = useState(null);

  const stage = STAGES[activeStage];

  const speak = useCallback((text) => {
    if (!voiceEnabled) return;
    const synth = speechSynthRef.current;
    if (!synth || typeof window === 'undefined' || !window.SpeechSynthesisUtterance) {
      setVoiceStatus('Speech synthesis is not supported by this browser.');
      return;
    }

    synth.cancel();
    const voices = synth.getVoices();
    const languagePrefix = voiceLanguage.split('-')[0];
    const voice =
      voices.find((item) => item.lang.toLowerCase() === voiceLanguage.toLowerCase()) ||
      voices.find((item) => item.lang.toLowerCase().startsWith(languagePrefix)) ||
      voices.find((item) => item.default) ||
      voices[0];

    const utterance = new window.SpeechSynthesisUtterance(text);
    if (voice) utterance.voice = voice;
    utterance.lang = voice?.lang || voiceLanguage;
    utterance.rate = 0.92;
    utterance.pitch = 1;
    utterance.onerror = () => setVoiceStatus('Voice playback failed. Check browser audio permissions.');
    synth.speak(utterance);
    setVoiceStatus(
      voice
        ? `${voiceLanguage === 'hi-IN' ? 'Hindi' : 'English'} voice ready.`
        : 'Using the browser default voice.'
    );
  }, [voiceEnabled, voiceLanguage]);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.speechSynthesis) {
      return;
    }

    const synth = window.speechSynthesis;
    speechSynthRef.current = synth;
    const refreshVoices = () => {
      const voices = synth.getVoices();
      const languagePrefix = voiceLanguage.split('-')[0];
      const usable = voices.some(
        (voice) => voice.lang.toLowerCase().startsWith(languagePrefix)
      );
      setVoiceStatus(
        usable
          ? `${voiceLanguage === 'hi-IN' ? 'Hindi' : 'English'} voice ready.`
          : `No usable ${voiceLanguage === 'hi-IN' ? 'Hindi' : 'English'} voice is available.`
      );
    };

    const refreshTimer = window.setTimeout(refreshVoices, 0);
    if (typeof synth.addEventListener === 'function') {
      synth.addEventListener('voiceschanged', refreshVoices);
    } else {
      synth.onvoiceschanged = refreshVoices;
    }
    return () => {
      window.clearTimeout(refreshTimer);
      if (typeof synth.removeEventListener === 'function') {
        synth.removeEventListener('voiceschanged', refreshVoices);
      } else {
        synth.onvoiceschanged = null;
      }
    };
  }, [voiceLanguage]);

  const stopCamera = useCallback(() => {
    if (animationRef.current) cancelAnimationFrame(animationRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraReady(false);
  }, []);

  const captureFrame = useCallback(() => {
    if (captureInProgressRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) {
      setCameraError('Camera frame is not ready yet. Please try again.');
      return;
    }
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) {
      setCameraError('Camera dimensions are not available yet. Please try again.');
      return;
    }
    captureInProgressRef.current = true;

    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d');
    if (!context) {
      captureInProgressRef.current = false;
      setCameraError('The camera frame could not be prepared.');
      return;
    }
    context.filter = 'brightness(1.08) contrast(1.05) saturate(1.04)';
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = 'high';
    context.save();
    context.translate(canvas.width, 0);
    context.scale(-1, 1);
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    context.restore();
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          captureInProgressRef.current = false;
          setCameraError('The camera frame could not be captured.');
          return;
        }
        const file = new File([blob], `${stage.key}-photo-${Date.now()}.jpg`, {
          type: 'image/jpeg',
        });
        const previewUrl = URL.createObjectURL(blob);
        setCapturePreview({ file, previewUrl });
        setCountdown(null);
        speak('Full body photo captured successfully.');
      },
      'image/jpeg',
      0.94
    );
  }, [stage.key, speak]);

  useEffect(() => {
    captureRef.current = captureFrame;
  }, [captureFrame]);

  const triggerCapture = useCallback(() => {
    if (!captureRef.current) {
      setCameraError('Camera capture is not ready. Please try again.');
      return;
    }
    captureRef.current();
  }, []);

  const startCamera = useCallback(async () => {
    stopCamera();
    setCameraError('');
    setCameraReady(false);
    setPoseReady(false);

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Camera capture is not supported in this browser.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1080 }, height: { ideal: 1440 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraReady(true);

      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm'
      );
      const modelAssetPath =
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task';
      try {
        landmarkerRef.current = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath, delegate: 'GPU' },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      } catch {
        landmarkerRef.current = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath, delegate: 'CPU' },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      }
      setPoseReady(true);
      setInstruction('Position your full body inside the camera frame.');
    } catch (error) {
      setCameraError(error.message || 'Camera or pose detection could not be started.');
    }
  }, [stopCamera]);

  useEffect(() => {
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    if (!cameraReady || !videoRef.current || !streamRef.current) return;
    const video = videoRef.current;
    const stream = streamRef.current;
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;

    const playVideo = () => {
      video.play().catch(() => {
        setCameraError('The camera video could not be played. Please restart the camera.');
      });
    };
    video.addEventListener('loadedmetadata', playVideo);
    if (video.readyState >= 1) playVideo();

    return () => {
      video.removeEventListener('loadedmetadata', playVideo);
    };
  }, [cameraReady]);

  useEffect(() => {
    if (!cameraReady || !poseReady || !videoRef.current || capturePreview) return;
    let lastDetect = 0;

    const detect = (timestamp) => {
      const video = videoRef.current;
      const landmarker = landmarkerRef.current;
      if (video && landmarker && timestamp - lastDetect > 90) {
        lastDetect = timestamp;
        try {
          const result = landmarker.detectForVideo(video, timestamp);
          const rawLandmarks = result.landmarks?.[0];
          const landmarks = rawLandmarks?.map((point) => ({ ...point, x: 1 - point.x }));
          const analysis = analyzePose(landmarks);
          setIsAligned(analysis.aligned);
          setInstruction(analysis.instruction);

          const stablePose = Boolean(landmarks) && REQUIRED_LANDMARKS.every((index) => {
            const current = landmarks[index];
            const baseline = poseBaselineRef.current?.[index];
            return (
              current &&
              baseline &&
              Math.abs(current.x - baseline.x) < 0.018 &&
              Math.abs(current.y - baseline.y) < 0.018
            );
          });

          if (analysis.aligned) {
            if (!stableSinceRef.current) {
              stableSinceRef.current = timestamp;
              poseBaselineRef.current = landmarks;
            } else if (!stablePose) {
              stableSinceRef.current = timestamp;
              poseBaselineRef.current = landmarks;
              countdownStartedRef.current = false;
              setCountdown(null);
            }
            const seconds = (timestamp - stableSinceRef.current) / 1000;
            if (seconds >= 1.5 && !countdownStartedRef.current) {
              countdownStartedRef.current = true;
              setCountdown(3);
            }
          } else {
            setIsAligned(false);
            stableSinceRef.current = null;
            countdownStartedRef.current = false;
            setCountdown(null);
          }
        } catch {
          setIsAligned(false);
          stableSinceRef.current = null;
          poseBaselineRef.current = null;
          setInstruction('Pose detection is paused. Keep still and try again.');
        }
      }
      animationRef.current = requestAnimationFrame(detect);
    };

    animationRef.current = requestAnimationFrame(detect);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [cameraReady, poseReady, capturePreview, stage.key]);

  useEffect(() => {
    if (countdown === null) return;
    if (countdown === 0) {
      triggerCapture();
      return;
    }
    const timer = setTimeout(() => setCountdown((value) => (value === null ? null : value - 1)), 850);
    return () => clearTimeout(timer);
  }, [countdown, triggerCapture]);

  const confirmCapture = useCallback(() => {
    if (!capturePreview || photoSavedRef.current) return;
    photoSavedRef.current = true;
    onSelectPhoto(stage.key, {
      file: capturePreview.file,
      previewUrl: capturePreview.previewUrl,
      name: capturePreview.file.name,
      sizeBytes: capturePreview.file.size,
    });
    setCapturePreview(null);
    captureInProgressRef.current = false;
    stableSinceRef.current = null;
    countdownStartedRef.current = false;
    setCountdown(null);
    speak('Full body photo captured successfully.');
    stopCamera();
  }, [capturePreview, onSelectPhoto, speak, stage.key, stopCamera]);

  const retakeCompleted = (index) => {
    onRemovePhoto(STAGES[index].key);
    poseBaselineRef.current = null;
    countdownStartedRef.current = false;
    setCountdown(null);
    setManualWarning(false);
    photoSavedRef.current = false;
    setActiveStage(index);
    window.setTimeout(() => startCamera(), 0);
  };

  const deleteCompleted = (index) => {
    onRemovePhoto(STAGES[index].key);
    setPreviewView(null);
    setActiveStage(index);
    window.setTimeout(() => startCamera(), 0);
  };

  const retakePreview = () => {
    if (capturePreview?.previewUrl) URL.revokeObjectURL(capturePreview.previewUrl);
    setCapturePreview(null);
    captureInProgressRef.current = false;
    photoSavedRef.current = false;
    setManualWarning(false);
    stableSinceRef.current = null;
    poseBaselineRef.current = null;
    countdownStartedRef.current = false;
    setCountdown(null);
    window.setTimeout(() => startCamera(), 0);
  };

  const handleConsentChange = (checked) => {
    onConsentChange(checked);
    if (checked) {
      startCamera();
      speak(getStageVoice('front', voiceLanguage));
    } else {
      stopCamera();
    }
  };

  const isComplete = Boolean(photos.front);
  const captureStatus =
    countdown === 0
      ? 'CAPTURING PHOTO'
      : countdown !== null
        ? 'HOLD STILL'
        : isAligned
          ? 'FULL BODY DETECTED'
          : 'SEARCHING FOR PERSON';

  const handleManualCapture = () => {
    if (!isAligned) {
      setManualWarning(true);
      return;
    }
    triggerCapture();
  };

  const acknowledgeManualCapture = () => {
    setManualWarning(false);
    triggerCapture();
  };

  return (
    <section className="smart-scanner">
      <div className="smart-scanner__top">
        <div>
          <span className="smart-scanner__eyebrow">SMART FRONT BODY SCAN</span>
          <h2>Live Body Alignment</h2>
        </div>
      </div>

      {!consent ? (
        <div className="smart-scanner__consent">
          <ShieldCheck size={22} />
          <div>
            <strong>Biometric photo consent required</strong>
            <p>Pose detection runs locally in your browser. Photos are saved only after you confirm them and choose Save My Photos.</p>
          </div>
          <label>
            <input type="checkbox" checked={consent} onChange={(event) => handleConsentChange(event.target.checked)} />
            <span>I consent to STYLE AI processing my confirmed front body photograph.</span>
          </label>
        </div>
      ) : isComplete ? (
        <div className="smart-scanner__review">
          <div className="smart-scanner__complete">
            <CheckCircle2 size={28} />
            <div>
              <strong>YOUR FRONT PHOTO IS READY!</strong>
              <span>PHOTO CAPTURED SUCCESSFULLY</span>
            </div>
          </div>
          <div className="smart-scanner__cards">
            {STAGES.map((item, index) => (
              <article key={item.key}>
                <img src={photos[item.key]?.previewUrl} alt={`${item.label} captured photograph`} />
                <div>
                  <strong>{item.label}</strong>
                  <div className="smart-scanner__card-actions">
                    <button type="button" onClick={() => setPreviewView(item.key)}>
                      Preview Photo
                    </button>
                    <button type="button" onClick={() => retakeCompleted(index)}>
                      <RotateCcw size={14} /> Retake Photo
                    </button>
                    <button type="button" onClick={() => deleteCompleted(index)}>
                      Delete Photo
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>

          {previewView && (
            <div className="smart-scanner__preview-modal" role="dialog" aria-label="Photo preview">
              <button type="button" onClick={() => setPreviewView(null)} aria-label="Close photo preview">
                <X size={18} />
              </button>
              <img src={photos[previewView]?.previewUrl} alt={`${previewView} body photograph`} />
            </div>
          )}
        </div>
      ) : (
        <div className="smart-scanner__stage">
          <div className="smart-scanner__viewport">
            {capturePreview ? (
              <img src={capturePreview.previewUrl} alt={`${stage.label} captured preview`} className="smart-scanner__captured" />
            ) : (
              <>
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="smart-scanner__video"
                  onLoadedMetadata={(event) => event.currentTarget.play().catch(() => {
                    setCameraError('The camera video could not be played. Please restart the camera.');
                  })}
                />
                {countdown !== null && <div className="smart-scanner__countdown">{countdown || 'CAPTURE'}</div>}
              </>
            )}
            <canvas ref={canvasRef} hidden />
            <div className="smart-scanner__stage-label">{stage.label}</div>
            {!capturePreview && (
              <div className={`smart-scanner__body-status ${isAligned ? 'is-detected' : ''}`}>
                <span />
                {isAligned ? 'FULL BODY DETECTED' : 'SEARCHING FOR FULL BODY...'}
              </div>
            )}
          </div>

          <div className="smart-scanner__panel">
            <div className="smart-scanner__instruction">
              <span>LIVE ALIGNMENT</span>
              <strong>{capturePreview ? stage.success : captureStatus}</strong>
              <p>{capturePreview ? 'Review the actual camera photograph.' : instruction}</p>
              {!capturePreview && <p className="smart-scanner__detail">{stage.detail}</p>}
            </div>

            {captureStatus === 'FULL BODY DETECTED' && !capturePreview && (
              <div className="smart-scanner__perfect">
                <CheckCircle2 size={18} /> FULL BODY DETECTED
              </div>
            )}

            {cameraError && <div className="smart-scanner__error">{cameraError}</div>}

            <div className="smart-scanner__voice-controls">
              <select
                value={voiceLanguage}
                onChange={(event) => setVoiceLanguage(event.target.value)}
                aria-label="Voice language"
              >
                <option value="en-IN">English</option>
                <option value="hi-IN">Hindi</option>
              </select>
              <button type="button" onClick={() => speak(getStageVoice(stage.key, voiceLanguage))}>
                <Volume2 size={15} /> SPEAK INSTRUCTION
              </button>
              <button
                type="button"
                onClick={() => {
                  setVoiceEnabled((enabled) => !enabled);
                  if (voiceEnabled) speechSynthRef.current?.cancel();
                }}
              >
                {voiceEnabled ? <VolumeX size={15} /> : <Volume2 size={15} />}
                {voiceEnabled ? 'MUTE' : 'UNMUTE'}
              </button>
              <button
                type="button"
                disabled={!voiceEnabled}
                onClick={() =>
                  speak(
                    voiceLanguage === 'hi-IN'
                      ? 'यह आवाज़ परीक्षण है।'
                      : 'This is a voice test.'
                  )
                }
              >
                TEST VOICE
              </button>
            </div>
            <p className="smart-scanner__voice-status">{voiceStatus}</p>

            {!capturePreview && (
              <div className="smart-scanner__actions">
                {cameraReady && (
                  <button type="button" className="btn btn--outline" onClick={stopCamera}>
                    <X size={15} /> STOP CAMERA
                  </button>
                )}
                <button type="button" className="btn btn--outline" onClick={startCamera}>
                  <Camera size={15} /> RESTART CAMERA
                </button>
                <button
                  type="button"
                  className="btn btn--gold smart-scanner__capture-button"
                  disabled={!cameraReady}
                  onClick={handleManualCapture}
                >
                  <Camera size={15} /> CAPTURE PHOTO
                </button>
              </div>
            )}

            {manualWarning && (
              <div className="smart-scanner__manual-warning" role="alert">
                <strong>FULL BODY NOT DETECTED</strong>
                <p>The photograph may be incomplete. Continue only if you want to capture it manually.</p>
                <div>
                  <button type="button" onClick={() => setManualWarning(false)}>CANCEL</button>
                  <button type="button" onClick={acknowledgeManualCapture}>CAPTURE ANYWAY</button>
                </div>
              </div>
            )}

            {capturePreview && (
              <div className="smart-scanner__capture-actions">
                <button type="button" className="btn btn--outline" onClick={retakePreview}>
                  <RotateCcw size={15} /> RETAKE PHOTO
                </button>
                <button type="button" className="btn btn--gold" onClick={confirmCapture}>
                  <Check size={15} /> CONFIRM PHOTO
                </button>
              </div>
            )}
          </div>
        </div>
      )}

    </section>
  );
}
