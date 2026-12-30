import { useState, useMemo } from 'react';
import { Link } from 'react-router-dom';
import {
  ScanLine,
  ShoppingBag,
  SunMedium,
  Sliders,
  CheckCircle2,
  User,
  Bookmark,
  Ruler,
} from 'lucide-react';
import { VTO_AVATARS } from '../data/catalogData';
import { TRYON_CATEGORIES, TRYON_GARMENTS } from '../data/garmentCatalog';
import { useStore } from '../context/useStore';
import { useAvatar } from '../context/useAvatar';
import AvatarViewer3D from '../components/AvatarViewer3D';
import './VirtualTryOnPage.css';
import './VirtualTryOnOptions.css';

const LIGHTING_MODES = [
  { id: 'obsidian', label: 'Obsidian Rim' },
  { id: 'champagne', label: 'Champagne Warmth' },
  { id: 'sage', label: 'Sage Biometric' },
];

export default function VirtualTryOn() {
  const { fitProfile, updateFitProfile, addToCart, showToast } = useStore();
  const {
    avatarMode,
    setAvatarMode,
    selectedGarment,
    selectedColor,
    setSelectedColor,
    selectedSize,
    setSelectedSize,
    selectOutfitGarment,
    saveCurrentOutfit,
  } = useAvatar();

  const [demoAvatarId, setDemoAvatarId] = useState('female-atelier');
  const [lighting, setLighting] = useState('obsidian');
  const [activeCategory, setActiveCategory] = useState(
    selectedGarment?.category || TRYON_CATEGORIES[3]
  );

  const activeDemoAvatar =
    VTO_AVATARS.find((a) => a.id === demoAvatarId) || VTO_AVATARS[0];

  const liveFitTelemetry = useMemo(() => {
    const bmi =
      fitProfile.weightKg /
      ((fitProfile.heightCm / 100) * (fitProfile.heightCm / 100));
    let rec = 'M';
    let score = 99.1;
    if (bmi < 19.5 && fitProfile.heightCm < 170) {
      rec = 'XS';
      score = 98.9;
    } else if (bmi < 21.8 && fitProfile.heightCm < 178) {
      rec = 'S';
      score = 99.4;
    } else if (bmi < 24.5 && fitProfile.heightCm < 185) {
      rec = 'M';
      score = 99.6;
    } else if (bmi < 27.5) {
      rec = 'L';
      score = 98.8;
    } else {
      rec = 'XL';
      score = 98.4;
    }
    return { recommendedSize: rec, score: score.toFixed(1) };
  }, [fitProfile]);

  const demoProportionScale = useMemo(() => {
    const hScale = fitProfile.heightCm / activeDemoAvatar.defaultHeight;
    const wRatio = fitProfile.weightKg / activeDemoAvatar.defaultWeight;
    const xzScale = Math.min(1.16, Math.max(0.88, 1 + (wRatio - 1) * 0.38));
    return {
      x: +xzScale.toFixed(3),
      y: +Math.min(1.12, Math.max(0.9, hScale)).toFixed(3),
      z: +xzScale.toFixed(3),
    };
  }, [fitProfile.heightCm, fitProfile.weightKg, activeDemoAvatar]);

  const demoMeasurements = useMemo(
    () => ({
      ...activeDemoAvatar.measurements,
      heightCm: fitProfile.heightCm,
      weightKg: fitProfile.weightKg,
      recommendedSize: liveFitTelemetry.recommendedSize,
    }),
    [activeDemoAvatar, fitProfile.heightCm, fitProfile.weightKg, liveFitTelemetry.recommendedSize]
  );

  const categoryGarments = TRYON_GARMENTS.filter(
    (g) => g.category === activeCategory
  );

  const handleCategoryClick = (cat) => {
    setActiveCategory(cat);
    const first = TRYON_GARMENTS.find((g) => g.category === cat);
    if (first) {
      selectOutfitGarment(first, true);
    }
  };

  const handleAddDemoBag = () => {
    addToCart(
      {
        id: selectedGarment.id,
        name: `${selectedGarment.name} (${selectedColor.name})`,
        price: selectedGarment.price,
        image: selectedGarment.image,
        sizes: selectedGarment.sizes,
      },
      selectedSize
    );
  };

  return (
    <div className="vto-studio-page">
      <div className="container">
        {/* Studio Header */}
        <header className="vto-studio-head">
          <div>
            <p className="section-eyebrow">Neural Fitting Room · Guest Ready</p>
            <h1 className="vto-studio-head__title">
              Virtual <em>Try-On Studio</em>
            </h1>
          </div>

        </header>

        {/* TWO CLEARLY VISIBLE AVATAR OPTIONS */}
        <section className="vto-options-grid" aria-label="Avatar Selection Options">
          {/* OPTION 1: DEMO AVATAR */}
          <article
            className={`vto-option-card ${
              avatarMode === 'demo' ? 'vto-option-card--active' : ''
            }`}
          >
            <div className="vto-option-card__top">
              <span className="vto-option-tag">OPTION 1 · DEMO AVATAR</span>
              {avatarMode === 'demo' && (
                <span className="vto-option-pill">Active Now</span>
              )}
            </div>
            <h2>Sample Atelier Avatar</h2>
            <p>
              Browse freely without login. Try curated outfits, switch colors,
              and preview garment proportions on our interactive 3D demo avatar.
            </p>
            <div className="vto-option-card__actions">
              <button
                type="button"
                className={`btn ${
                  avatarMode === 'demo' ? 'btn--gold' : 'btn--outline'
                }`}
                onClick={() => {
                  setAvatarMode('demo');
                  showToast('Switched to Demo Avatar. Your outfit selection is preserved.');
                }}
              >
                <User size={15} />
                <span>USE DEMO AVATAR</span>
              </button>
              <Link
                to="/virtual-try-on/live"
                className="btn btn--gold"
                style={{ marginTop: 10, display: 'inline-flex', alignItems: 'center', gap: 8, textDecoration: 'none' }}
              >
                <ScanLine size={15} />
                <span>UPLOAD PHOTO & TRY ON</span>
              </Link>
            </div>
          </article>

        </section>

        {/* Three-Panel Demo Avatar Interactive Workbench */}
        <div className="vto-workbench">
          {/* Left Calibration Column */}
          <aside className="vto-panel">
            <div className="vto-panel__section">
              <span className="vto-panel__label">
                <ScanLine size={13} /> Demo Avatar Model
              </span>
              <div className="vto-avatar-switcher">
                {VTO_AVATARS.map((av) => (
                  <button
                    key={av.id}
                    type="button"
                    className={`vto-avatar-btn ${
                      demoAvatarId === av.id ? 'vto-avatar-btn--active' : ''
                    }`}
                    onClick={() => {
                      setDemoAvatarId(av.id);
                      updateFitProfile({
                        heightCm: av.defaultHeight,
                        weightKg: av.defaultWeight,
                      });
                    }}
                  >
                    <strong>{av.label}</strong>
                    <span>{av.subtitle}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="vto-panel__section">
              <span className="vto-panel__label">
                <Sliders size={13} /> Demo Proportion Sliders
              </span>

              <div className="vto-slider-group">
                <div className="vto-slider-row">
                  <label htmlFor="vto-height">Height</label>
                  <span>{fitProfile.heightCm} cm</span>
                </div>
                <input
                  id="vto-height"
                  type="range"
                  min="152"
                  max="198"
                  value={fitProfile.heightCm}
                  onChange={(e) =>
                    updateFitProfile({ heightCm: Number(e.target.value) })
                  }
                />
              </div>

              <div className="vto-slider-group">
                <div className="vto-slider-row">
                  <label htmlFor="vto-weight">Weight</label>
                  <span>{fitProfile.weightKg} kg</span>
                </div>
                <input
                  id="vto-weight"
                  type="range"
                  min="44"
                  max="112"
                  value={fitProfile.weightKg}
                  onChange={(e) =>
                    updateFitProfile({ weightKg: Number(e.target.value) })
                  }
                />
              </div>
            </div>

            <div className="vto-panel__section">
              <span className="vto-panel__label">
                <SunMedium size={13} /> Studio Lighting Mood
              </span>
              <div className="vto-lighting-grid">
                {LIGHTING_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`vto-light-btn ${
                      lighting === m.id ? 'vto-light-btn--active' : ''
                    }`}
                    onClick={() => setLighting(m.id)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="button"
              className="btn btn--outline vto-lock-btn"
              onClick={() =>
                updateFitProfile({ size: liveFitTelemetry.recommendedSize })
              }
            >
              <CheckCircle2 size={14} />
              <span>Lock AI Size {liveFitTelemetry.recommendedSize}</span>
            </button>
          </aside>

          {/* Center 3D demo GLB stage */}
          <AvatarViewer3D
            modelUrl={activeDemoAvatar.modelUrl}
            measurements={demoMeasurements}
            garment={selectedGarment}
            garmentColor={selectedColor}
            selectedSize={selectedSize}
            lighting={lighting}
            proportionScale={demoProportionScale}
          />

          {/* Right Outfit Selector & Actions */}
          <aside className="vto-panel vto-panel--rack">
            <div className="vto-panel__section">
              <span className="vto-panel__label">Clothing Categories</span>
              <div className="pts-cat-grid">
                {TRYON_CATEGORIES.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    className={`pts-cat-btn ${
                      activeCategory === cat ? 'pts-cat-btn--active' : ''
                    }`}
                    onClick={() => handleCategoryClick(cat)}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            <div className="vto-panel__section">
              <span className="vto-panel__label">Outfit Selection</span>
              <div className="pts-garment-cards">
                {categoryGarments.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    className={`pts-garment-btn ${
                      selectedGarment.id === item.id ? 'pts-garment-btn--active' : ''
                    }`}
                    onClick={() => selectOutfitGarment(item, true)}
                  >
                    <img src={item.image} alt={item.name} />
                    <div>
                      <strong>{item.name}</strong>
                      <span>${item.price.toLocaleString()}</span>
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div className="vto-panel__section">
              <span className="vto-panel__label">
                Colour · {selectedColor.name}
              </span>
              <div className="pts-swatches">
                {selectedGarment.colors.map((c) => (
                  <button
                    key={c.name}
                    type="button"
                    aria-label={`Select color ${c.name}`}
                    className={`pts-swatch ${
                      selectedColor.name === c.name ? 'pts-swatch--active' : ''
                    }`}
                    style={{ backgroundColor: c.hex }}
                    onClick={() => setSelectedColor(c)}
                  />
                ))}
              </div>

              <span className="vto-panel__label">Size</span>
              <div className="vto-rack-sizes">
                {selectedGarment.sizes.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className={`product-card__size-btn ${
                      selectedSize === s ? 'product-card__size-btn--active' : ''
                    }`}
                    onClick={() => setSelectedSize(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>

            <div className="pts-cta-stack">
              <button
                type="button"
                className="btn btn--gold"
                onClick={handleAddDemoBag}
              >
                <ShoppingBag size={15} />
                <span>Add · ${selectedGarment.price.toLocaleString()}</span>
              </button>

              <button
                type="button"
                className="btn btn--outline"
                onClick={() =>
                  saveCurrentOutfit(() =>
                    showToast('Outfit saved to your STYLE AI Lookbook.')
                  )
                }
              >
                <Bookmark size={15} />
                <span>Save Outfit</span>
              </button>

              <Link to="/create-avatar" className="btn btn--outline">
                <Ruler size={15} />
                <span>Try This On My Personal Avatar</span>
              </Link>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
