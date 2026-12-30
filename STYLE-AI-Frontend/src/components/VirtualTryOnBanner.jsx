import { useState } from 'react';
import { Link } from 'react-router-dom';
import { ScanLine, Sparkles, Layers, Ruler, ArrowRight, UserPlus } from 'lucide-react';
import './VirtualTryOnBanner.css';

const GARMENT_PRESETS = [
  {
    id: 'tuxedo',
    label: 'Savile Noir Tuxedo',
    fitScore: '99.4% Match',
    drapeNote: 'Tailored Shoulder · Tapered Break',
  },
  {
    id: 'trench',
    label: 'Aurelia Silk-Wool Trench',
    fitScore: '98.8% Match',
    drapeNote: 'Elongated Line · Belted Waist',
  },
  {
    id: 'velvet',
    label: 'Gilded Satin Blazer',
    fitScore: '99.1% Match',
    drapeNote: 'Sculpted Lapel · Fluid Sleeve',
  },
];

export default function VirtualTryOnBanner({ selectedProduct, onExploreClick }) {
  const [activeLook, setActiveLook] = useState(GARMENT_PRESETS[0]);

  return (
    <section id="virtual-try-on" className="section vto-section">
      <div className="container">
        <div className="vto-banner">
          <div className="vto-banner__sage-glow" aria-hidden="true" />
          <div className="vto-banner__gold-glow" aria-hidden="true" />

          {/* Left Copy */}
          <div className="vto-banner__content">
            <div className="vto-banner__pill">
              <ScanLine size={14} />
              <span>AI Virtual Try-On Studio · Preview</span>
            </div>

            <h2 className="vto-banner__title">
              See Every Drape On Your <em>Digital Twin</em>
            </h2>

            <p className="vto-banner__desc">
              Step inside our neural fitting room. Preview bespoke cuts, fabric
              movement, and lapel proportions on a calibrated full-body luxury
              fashion avatar before committing to your piece.
            </p>

            {selectedProduct && (
              <div className="vto-banner__selected">
                <Sparkles size={14} />
                <span>
                  Loaded preview garment: <strong>{selectedProduct.name}</strong>
                </span>
              </div>
            )}

            {/* Quick Look Switcher Preview */}
            <div className="vto-banner__presets">
              <span className="vto-banner__preset-label">
                Demo Silhouette Calibration:
              </span>
              <div className="vto-banner__preset-row">
                {GARMENT_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className={`vto-preset-chip ${
                      activeLook.id === preset.id ? 'vto-preset-chip--active' : ''
                    }`}
                    onClick={() => setActiveLook(preset)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="vto-banner__specs">
              <div className="vto-spec">
                <Ruler size={16} />
                <div>
                  <strong>14-Point Body Mapping</strong>
                  <span>Shoulder slope, torso length & drape tolerance</span>
                </div>
              </div>
              <div className="vto-spec">
                <Layers size={16} />
                <div>
                  <strong>Cloth Physics Preview</strong>
                  <span>Interactive 3D studio arriving in Phase II</span>
                </div>
              </div>
            </div>

            <div className="vto-banner__cta" style={{ display: 'flex', flexWrap: 'wrap', gap: '14px' }}>
              <button
                type="button"
                className="btn btn--gold"
                onClick={onExploreClick}
              >
                <span>Explore Virtual Try-On</span>
                <ArrowRight size={15} />
              </button>
              <Link to="/create-avatar" className="btn btn--outline">
                <UserPlus size={15} />
                <span>CREATE MY AVATAR</span>
              </Link>
            </div>
          </div>

          {/* Right Realistic Full-Body Avatar Showcase */}
          <div className="vto-banner__visual">
            <div className="vto-avatar-stage">
              <div className="vto-avatar-stage__grid" aria-hidden="true" />
              <img
                src="/images/vto-avatar.jpg"
                alt="Realistic full-body luxury fashion avatar standing on biometric gold calibration ring"
                className="vto-avatar-stage__img"
              />

              <div className="vto-hud-card vto-hud-card--top">
                <span className="vto-hud-card__eyebrow">AI Fit Engine</span>
                <p className="vto-hud-card__value">{activeLook.fitScore}</p>
              </div>

              <div className="vto-hud-card vto-hud-card--bottom">
                <span className="vto-hud-card__eyebrow">{activeLook.label}</span>
                <p className="vto-hud-card__note">{activeLook.drapeNote}</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
