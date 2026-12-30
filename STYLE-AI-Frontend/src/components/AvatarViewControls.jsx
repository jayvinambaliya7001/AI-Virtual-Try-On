import {
  User,
  ZoomIn,
  ZoomOut,
  RotateCcw,
} from 'lucide-react';
import './AvatarViewControls.css';

export default function AvatarViewControls({
  activeView,
  onFrontView,
  onZoomIn,
  onZoomOut,
  onResetView,
}) {
  return (
    <div className="v3d-controls" role="toolbar" aria-label="3D Avatar view controls">
      {/* View selection */}
      <div className="v3d-views-row" role="group" aria-label="Avatar angle presets">
        <button
          type="button"
          className={`v3d-view-btn ${activeView === 'front' ? 'v3d-view-btn--active' : ''}`}
          aria-pressed={activeView === 'front'}
          onClick={onFrontView}
        >
          <User size={13} />
          <span>FRONT VIEW</span>
        </button>
      </div>

      {/* Zoom and reset controls */}
      <div className="v3d-utility-row">
        <button
          type="button"
          className="v3d-util-btn"
          onClick={onZoomIn}
          aria-label="Zoom In"
          title="Zoom In"
        >
          <ZoomIn size={15} />
          <span>Zoom In</span>
        </button>

        <button
          type="button"
          className="v3d-util-btn"
          onClick={onZoomOut}
          aria-label="Zoom Out"
          title="Zoom Out"
        >
          <ZoomOut size={15} />
          <span>Zoom Out</span>
        </button>

        <button
          type="button"
          className="v3d-util-btn"
          onClick={onResetView}
          aria-label="Reset View"
          title="Reset View"
        >
          <RotateCcw size={14} />
          <span>Reset</span>
        </button>

      </div>
    </div>
  );
}
