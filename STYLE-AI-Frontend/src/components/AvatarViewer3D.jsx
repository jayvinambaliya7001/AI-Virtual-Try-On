import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { Loader2, AlertCircle } from 'lucide-react';
import AvatarViewControls from './AvatarViewControls';
import './AvatarViewer3D.css';

const ROTATION_TRANSITION_MS = 700; // 600–800ms smooth ease-in-out

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function normalizeRadians(rad) {
  const twoPi = Math.PI * 2;
  return ((rad % twoPi) + twoPi) % twoPi;
}

function shortestAngularDelta(fromRad, toRad) {
  const twoPi = Math.PI * 2;
  let diff = normalizeRadians(toRad) - normalizeRadians(fromRad);
  if (diff > Math.PI) diff -= twoPi;
  if (diff < -Math.PI) diff += twoPi;
  return diff;
}

/**
 * Builds a tailored 3D garment group fitted proportionally to the loaded avatar's
 * measurements and silhouette type. Placed inside modelPivotRef so it rotates with the avatar.
 */
function createFittedGarmentGroup(garment, colorHex, measurements, avatarBounds) {
  const group = new THREE.Group();
  group.name = 'FittedGarmentOverlay';
  if (!garment) return group;

  const H = avatarBounds?.sizeY || ((measurements?.heightCm || 173) / 100);
  const shoulderHalf = Math.min(0.28, Math.max(0.175, (measurements?.shoulderWidthCm || 43) / 196));
  const chestRx = Math.min(0.23, Math.max(0.135, (measurements?.chestCm || 94) / 550));
  const waistRx = Math.min(0.20, Math.max(0.11, (measurements?.waistCm || 76) / 515));
  const hipRx = Math.min(0.24, Math.max(0.14, (measurements?.hipsCm || 97) / 540));
  const depthScale = measurements?.depthScale || 1;

  const fabricMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(colorHex || '#141414'),
    roughness: garment.silhouette === 'dress' || garment.silhouette === 'shirt' ? 0.34 : 0.65,
    metalness: garment.silhouette === 'dress' ? 0.22 : 0.08,
    side: THREE.DoubleSide,
  });

  const goldTrimMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#C6A15B'),
    roughness: 0.28,
    metalness: 0.85,
  });

  const makeLoftedGarment = (rings, mat = fabricMat) => {
    const segs = 32;
    const positions = [];
    const indices = [];
    for (let r = 0; r < rings.length; r++) {
      const { y, rx, rz, zOffset = 0 } = rings[r];
      for (let j = 0; j <= segs; j++) {
        const t = (j / segs) * Math.PI * 2;
        positions.push(rx * Math.cos(t), y, zOffset + rz * Math.sin(t));
      }
    }
    const row = segs + 1;
    for (let r = 0; r < rings.length - 1; r++) {
      for (let j = 0; j < segs; j++) {
        const a = r * row + j;
        const b = a + row;
        indices.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return new THREE.Mesh(geo, mat);
  };

  const makeSleeves = (endFrac = 0.63, radiusScale = 1.12) => {
    const armR = 0.045 * (measurements?.chestProportion || 1) * radiusScale;
    const startY = 0.812 * H;
    const endY = endFrac * H;
    const len = Math.max(0.14, startY - endY);
    for (const side of [-1, 1]) {
      const geo = new THREE.CylinderGeometry(armR, armR * 0.86, len, 18, 1, true);
      const mesh = new THREE.Mesh(geo, fabricMat);
      mesh.position.set(side * (shoulderHalf + 0.024), (startY + endY) / 2, -0.004);
      mesh.rotation.z = side * -0.14;
      group.add(mesh);
    }
  };

  const makeLegs = (isJeans = false) => {
    const hipJointX = hipRx * 0.47;
    const topR = (isJeans ? 0.08 : 0.086) * (measurements?.hipProportion || 1);
    const botR = isJeans ? 0.052 : 0.068;
    const topY = 0.505 * H;
    const botY = 0.068 * H;
    const len = topY - botY;

    const band = new THREE.Mesh(
      new THREE.CylinderGeometry(waistRx * 1.07, hipRx * 1.04, 0.055 * H, 28),
      fabricMat
    );
    band.position.set(0, 0.525 * H, 0);
    group.add(band);

    for (const side of [-1, 1]) {
      const leg = new THREE.Mesh(
        new THREE.CylinderGeometry(topR, botR, len, 20),
        fabricMat
      );
      leg.position.set(side * hipJointX * 0.94, (topY + botY) / 2, 0.004);
      leg.rotation.z = side * -0.022;
      group.add(leg);
    }
  };

  const sil = garment.silhouette;

  if (sil === 'tee' || sil === 'shirt' || sil === 'hoodie' || sil === 'jacket' || sil === 'coord') {
    const ease = sil === 'jacket' || sil === 'hoodie' ? 1.13 : 1.07;
    const hemY = sil === 'jacket' ? 0.49 * H : 0.535 * H;
    const torso = makeLoftedGarment([
      { y: hemY, rx: hipRx * ease, rz: hipRx * 0.72 * depthScale * ease, zOffset: 0 },
      { y: 0.61 * H, rx: waistRx * ease, rz: waistRx * 0.74 * depthScale * ease, zOffset: 0.006 },
      { y: 0.745 * H, rx: chestRx * ease, rz: chestRx * 0.68 * depthScale * ease, zOffset: 0.012 },
      { y: 0.818 * H, rx: shoulderHalf * 1.03, rz: chestRx * 0.54 * depthScale * ease, zOffset: 0 },
      { y: 0.842 * H, rx: 0.072, rz: 0.066, zOffset: 0 },
    ]);
    group.add(torso);

    if (sil === 'tee') {
      makeSleeves(0.71, 1.06);
    } else {
      makeSleeves(0.505, sil === 'jacket' || sil === 'hoodie' ? 1.2 : 1.1);
    }

    if (sil === 'jacket' || sil === 'coord') {
      const clasp = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.008, 16), goldTrimMat);
      clasp.rotation.x = Math.PI / 2;
      clasp.position.set(0, 0.63 * H, waistRx * 0.76 * depthScale * ease + 0.008);
      group.add(clasp);
    }

    if (sil === 'hoodie') {
      const hood = new THREE.Mesh(
        new THREE.TorusGeometry(0.078, 0.025, 12, 24, Math.PI * 1.3),
        fabricMat
      );
      hood.position.set(0, 0.855 * H, -0.022);
      hood.rotation.x = Math.PI * 0.45;
      hood.rotation.z = -Math.PI * 0.15;
      group.add(hood);
    }

    if (sil === 'coord') {
      makeLegs(false);
    }
  } else if (sil === 'jeans' || sil === 'trousers') {
    makeLegs(sil === 'jeans');
  } else if (sil === 'dress') {
    const dress = makeLoftedGarment([
      { y: 0.13 * H, rx: hipRx * 1.48, rz: hipRx * 1.15 * depthScale, zOffset: 0 },
      { y: 0.34 * H, rx: hipRx * 1.22, rz: hipRx * 0.92 * depthScale, zOffset: 0 },
      { y: 0.515 * H, rx: hipRx * 1.06, rz: hipRx * 0.78 * depthScale, zOffset: -0.004 },
      { y: 0.61 * H, rx: waistRx * 1.04, rz: waistRx * 0.74 * depthScale, zOffset: 0.006 },
      { y: 0.745 * H, rx: chestRx * 1.05, rz: chestRx * 0.68 * depthScale, zOffset: 0.012 },
      { y: 0.818 * H, rx: shoulderHalf * 0.95, rz: chestRx * 0.52 * depthScale, zOffset: 0 },
    ]);
    group.add(dress);

    const belt = new THREE.Mesh(
      new THREE.TorusGeometry(waistRx * 0.98, 0.007, 10, 32),
      goldTrimMat
    );
    belt.rotation.x = Math.PI / 2;
    belt.position.set(0, 0.61 * H, 0.005);
    group.add(belt);
  }

  return group;
}

export default function AvatarViewer3D({
  modelUrl,
  measurements,
  garment,
  garmentColor,
  selectedSize,
  lighting = 'obsidian',
  proportionScale,
}) {
  const containerRef = useRef(null);
  const canvasHostRef = useRef(null);
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const controlsRef = useRef(null);
  const modelPivotRef = useRef(null);
  const avatarGroupRef = useRef(null);
  const garmentSlotRef = useRef(null);
  const boundsRef = useRef({ sizeY: 1.73, centerY: 0.86 });
  const lightsRef = useRef({});

  // Smooth Y-axis rotation state (lives in refs for 60fps RAF without re-renders)
  const rotStateRef = useRef({
    mode: 'front', // 'front' | 'right' | 'left'
    animating: false,
    startTime: 0,
    startAngle: 0,
    targetAngle: 0,
    lastFrameTime: 0,
  });

  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState('');
  const [activeView, setActiveView] = useState('front');
  const [displayAngleDeg, setDisplayAngleDeg] = useState(0);

  // Initialize Three.js scene once
  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0B0B0B');
    sceneRef.current = scene;

    const width = host.clientWidth || 720;
    const height = host.clientHeight || 560;

    const camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 30);
    camera.position.set(0, 1.0, 3.25);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    host.innerHTML = '';
    host.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.enablePan = false;
    controls.minDistance = 1.65;
    controls.maxDistance = 5.0;
    controls.minPolarAngle = 0.35;
    controls.maxPolarAngle = Math.PI * 0.56;
    controls.target.set(0, 0.86, 0);
    controlsRef.current = controls;

    // Luxury Studio Lighting
    const ambient = new THREE.AmbientLight('#fff8ed', 0.85);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight('#fff5e4', 1.85);
    keyLight.position.set(2.4, 3.2, 3.0);
    scene.add(keyLight);

    const goldRim = new THREE.DirectionalLight('#E3C98A', 1.35);
    goldRim.position.set(-2.5, 2.2, -2.4);
    scene.add(goldRim);

    const sageFill = new THREE.PointLight('#6a7d5c', 0.9, 8);
    sageFill.position.set(1.8, 1.1, -1.6);
    scene.add(sageFill);

    lightsRef.current = { ambient, keyLight, goldRim, sageFill };

    // Biometric Stage Plinth & Gold Ring (stays stationary while avatar rotates)
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(0.95, 48),
      new THREE.MeshStandardMaterial({
        color: '#121212',
        roughness: 0.72,
        metalness: 0.25,
      })
    );
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.68, 0.71, 64),
      new THREE.MeshBasicMaterial({
        color: '#C6A15B',
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.75,
      })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.002;
    scene.add(ring);

    const grid = new THREE.GridHelper(3.4, 18, '#362d1c', '#1a1a1a');
    grid.position.y = 0.001;
    scene.add(grid);

    // Unified Pivot for Avatar + Outfit so Y-axis rotation rotates the model itself
    const modelPivot = new THREE.Group();
    modelPivot.name = 'AvatarModelPivot';
    const avatarGroup = new THREE.Group();
    const garmentSlot = new THREE.Group();
    modelPivot.add(avatarGroup);
    modelPivot.add(garmentSlot);
    scene.add(modelPivot);

    modelPivotRef.current = modelPivot;
    avatarGroupRef.current = avatarGroup;
    garmentSlotRef.current = garmentSlot;

    let animId = 0;
    let lastHudUpdate = 0;

    const animate = (now) => {
      animId = requestAnimationFrame(animate);
      const rs = rotStateRef.current;
      rs.lastFrameTime = now;

      let finishedNow = false;
      if (rs.animating) {
        const elapsed = Math.max(0, now - rs.startTime);
        const t = Math.min(1, elapsed / ROTATION_TRANSITION_MS);
        const eased = easeInOutCubic(t);
        modelPivot.rotation.y =
          rs.startAngle + (rs.targetAngle - rs.startAngle) * eased;
        if (t >= 1) {
          modelPivot.rotation.y = normalizeRadians(rs.targetAngle);
          rs.animating = false;
          finishedNow = true;
        }
      }

      if (finishedNow || now - lastHudUpdate > 80) {
        lastHudUpdate = now;
        const deg =
          Math.round(
            THREE.MathUtils.radToDeg(normalizeRadians(modelPivot.rotation.y))
          ) % 360;
        setDisplayAngleDeg(deg);
      }

      controls.update();
      renderer.render(scene, camera);
    };
    animId = requestAnimationFrame(animate);

    const ro = new ResizeObserver(() => {
      if (!host) return;
      const w = host.clientWidth || 720;
      const h = host.clientHeight || 560;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(host);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  // Update Studio Lighting Mood without recreating scene
  useEffect(() => {
    const scene = sceneRef.current;
    const { ambient, keyLight, goldRim, sageFill } = lightsRef.current;
    if (!scene || !keyLight) return;

    if (lighting === 'champagne') {
      scene.background = new THREE.Color('#100e0a');
      ambient.color.set('#f1d6a8');
      ambient.intensity = 0.9;
      keyLight.color.set('#ffe9c2');
      keyLight.intensity = 2.1;
      goldRim.color.set('#E3C98A');
      goldRim.intensity = 1.85;
      sageFill.intensity = 0.45;
    } else if (lighting === 'sage') {
      scene.background = new THREE.Color('#0b0f0a');
      ambient.color.set('#cbd8c4');
      ambient.intensity = 0.85;
      keyLight.color.set('#eff5ec');
      keyLight.intensity = 1.65;
      goldRim.color.set('#C6A15B');
      goldRim.intensity = 1.1;
      sageFill.intensity = 1.95;
    } else {
      scene.background = new THREE.Color('#0B0B0B');
      ambient.color.set('#d9d6cf');
      ambient.intensity = 0.58;
      keyLight.color.set('#fff5e4');
      keyLight.intensity = 2.2;
      goldRim.color.set('#E3C98A');
      goldRim.intensity = 1.35;
      sageFill.intensity = 0.35;
    }
  }, [lighting]);

  // Apply subtle live height/weight scaling to pivot when sliders adjust demo proportions
  useEffect(() => {
    if (!modelPivotRef.current || !proportionScale) return;
    modelPivotRef.current.scale.set(
      proportionScale.x || 1,
      proportionScale.y || 1,
      proportionScale.z || 1
    );
  }, [proportionScale]);

  // Load GLB Model whenever modelUrl changes
  useEffect(() => {
    if (!modelUrl || !avatarGroupRef.current) return;
    let cancelled = false;
    const loader = new GLTFLoader();

    loader.load(
      modelUrl,
      (gltf) => {
        if (cancelled || !avatarGroupRef.current) return;
        const group = avatarGroupRef.current;
        group.clear();

        const root = gltf.scene;
        const box = new THREE.Box3().setFromObject(root);
        const size = new THREE.Vector3();
        const center = new THREE.Vector3();
        box.getSize(size);
        box.getCenter(center);

        // Normalize feet to y = 0, centered on X/Z
        root.position.set(-center.x, -box.min.y, -center.z);
        group.add(root);

        const normBox = new THREE.Box3().setFromObject(group);
        const normSize = new THREE.Vector3();
        normBox.getSize(normSize);

        boundsRef.current = {
          sizeY: normSize.y || 1.73,
          centerY: (normSize.y || 1.73) * 0.52,
        };

        if (controlsRef.current && cameraRef.current) {
          controlsRef.current.target.set(0, boundsRef.current.centerY, 0);
          cameraRef.current.position.set(0, boundsRef.current.centerY + 0.14, 3.25);
          controlsRef.current.update();
        }
        setLoadError('');
        setLoading(false);
      },
      undefined,
      (err) => {
        if (cancelled) return;
        setLoadError(err?.message || 'Unable to load 3D GLB model.');
        setLoading(false);
      }
    );

    return () => {
      cancelled = true;
    };
  }, [modelUrl]);

  // Update 3D garment overlay whenever garment, color, or measurements change
  useEffect(() => {
    const slot = garmentSlotRef.current;
    if (!slot || loading) return;
    slot.clear();
    const fitted = createFittedGarmentGroup(
      garment,
      garmentColor?.hex,
      measurements,
      boundsRef.current
    );
    slot.add(fitted);
  }, [garment, garmentColor, measurements, loading]);

  /**
   * Smoothly rotates the 3D avatar model itself around its Y-axis (600-800ms ease-in-out).
   * Also resets camera azimuth back to front so Front (0°), Right (90°), and Left (-90°)
   * always align consistently relative to the camera.
   */
  const rotateAvatarTo = (viewName, targetDegrees) => {
    const pivot = modelPivotRef.current;
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!pivot) return;

    setActiveView(viewName);

    if (cam && ctrl) {
      const cy = boundsRef.current.centerY;
      const dist = cam.position.distanceTo(ctrl.target) || 3.25;
      cam.position.set(0, cy + 0.14, dist);
      ctrl.target.set(0, cy, 0);
      ctrl.update();
    }

    const currentY = normalizeRadians(pivot.rotation.y);
    const targetRad = THREE.MathUtils.degToRad(targetDegrees);
    const delta = shortestAngularDelta(currentY, targetRad);

    rotStateRef.current = {
      mode: viewName,
      animating: true,
      startTime: performance.now(),
      startAngle: currentY,
      targetAngle: currentY + delta,
      lastFrameTime: performance.now(),
    };
  };

  const adjustZoom = (factor) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    const dir = new THREE.Vector3().subVectors(cam.position, ctrl.target);
    const nextLen = THREE.MathUtils.clamp(dir.length() * factor, 1.65, 5.0);
    dir.setLength(nextLen);
    cam.position.copy(ctrl.target).add(dir);
    ctrl.update();
  };

  const handleReset = () => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (cam && ctrl) {
      const cy = boundsRef.current.centerY;
      ctrl.target.set(0, cy, 0);
      cam.position.set(0, cy + 0.14, 3.25);
      ctrl.update();
    }
    rotateAvatarTo('front', 0);
  };

  return (
    <div
      ref={containerRef}
      className="v3d-stage"
      data-active-view={activeView}
      data-rotation-deg={displayAngleDeg}
    >
      <div ref={canvasHostRef} className="v3d-canvas-host" />

      {garment && (
        <div className="v3d-equipped-chip">
          <img src={garment.image} alt={garment.name} />
          <div>
            <span>Selected Outfit</span>
            <h4>{garment.name}</h4>
            <p>
              {garmentColor?.name} · Size {selectedSize || 'S'}
            </p>
          </div>
        </div>
      )}

      {loading && (
        <div className="v3d-overlay-state">
          <Loader2 size={24} className="spin-icon" />
          <span>Loading 3D GLB avatar...</span>
        </div>
      )}

      {loadError && (
        <div className="v3d-overlay-state v3d-overlay-state--err">
          <AlertCircle size={22} />
          <span>{loadError}</span>
        </div>
      )}

      <AvatarViewControls
        activeView={activeView}
        onFrontView={() => rotateAvatarTo('front', 0)}
        onZoomIn={() => adjustZoom(0.84)}
        onZoomOut={() => adjustZoom(1.18)}
        onResetView={handleReset}
      />
    </div>
  );
}
