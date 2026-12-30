import { useNavigate } from 'react-router-dom';
import { Sparkles, ArrowRight, ShieldCheck, ScanLine } from 'lucide-react';
import './HeroSection.css';

export default function HeroSection() {
  const navigate = useNavigate();

  return (
    <section id="hero" className="hero">
      {/* Ambient Obsidian & Gold Glows */}
      <div className="hero__ambient-gold" aria-hidden="true" />
      <div className="hero__ambient-sage" aria-hidden="true" />

      <div className="hero__inner container">
        {/* Left Column — Editorial Copy & CTAs */}
        <div className="hero__content animate-fade-up">
          <div className="hero__eyebrow">
            <Sparkles size={13} strokeWidth={1.75} />
            <span>Atelier Intelligence · Autumn / Winter 2026</span>
          </div>

          <h1 className="hero__title">
            YOUR STYLE.
            <br />
            <span>YOUR FIT.</span>
          </h1>

          <p className="hero__subtitle">
            Bespoke architectural tailoring meets precision garment intelligence.
            Discover curated obsidian silhouettes calibrated to your exact
            proportions before they ever leave the Paris atelier.
          </p>

          <div className="hero__cta-group">
            <button
              type="button"
              className="btn btn--gold"
              onClick={() => navigate('/collections')}
            >
              <span>SHOP COLLECTION</span>
              <ArrowRight size={15} strokeWidth={2} />
            </button>

            <button
              type="button"
              className="btn btn--outline"
              onClick={() => navigate('/virtual-try-on')}
            >
              <ScanLine size={15} strokeWidth={1.75} />
              <span>TRY YOUR LOOK</span>
            </button>
          </div>

          <div className="hero__metrics">
            <div className="hero__metric">
              <span className="hero__metric-value">99.2%</span>
              <span className="hero__metric-label">AI Fit Accuracy</span>
            </div>
            <div className="hero__metric-divider" />
            <div className="hero__metric">
              <span className="hero__metric-value">140+</span>
              <span className="hero__metric-label">Atelier Silhouettes</span>
            </div>
            <div className="hero__metric-divider" />
            <div className="hero__metric">
              <span className="hero__metric-value">
                <ShieldCheck size={16} /> Bespoke
              </span>
              <span className="hero__metric-label">Tailored Drape Guarantee</span>
            </div>
          </div>
        </div>

        {/* Right Column — Full-Body Uncropped Fashion Model */}
        <div className="hero__visual">
          <div className="hero__model-frame">
            <div className="hero__model-halo" aria-hidden="true" />
            <img
              src="/images/hero-model.jpg"
              alt="Full-body luxury fashion model wearing architectural black silk-wool coat with brushed gold hardware"
              className="hero__model-img"
            />
            <div className="hero__look-tag">
              <span className="hero__look-tag-dot" />
              <div>
                <p className="hero__look-tag-title">Aurelia Silk-Wool Trench</p>
                <p className="hero__look-tag-sub">AI Size Calibration · Look 01</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
