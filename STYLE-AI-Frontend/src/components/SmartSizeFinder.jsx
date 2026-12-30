import { useState, useMemo } from 'react';
import { Ruler, Sparkles, CheckCircle2, SlidersHorizontal } from 'lucide-react';
import './SmartSizeFinder.css';

const FIT_PREFERENCES = [
  { id: 'slim', label: 'Sculpted Slim', offset: -1 },
  { id: 'tailored', label: 'Atelier Tailored', offset: 0 },
  { id: 'relaxed', label: 'Architectural Relaxed', offset: 1 },
];

const GARMENT_TYPES = [
  'Outerwear & Coats',
  'Tailored Blazers',
  'Eveningwear & Silk',
  'Knitwear & Trousers',
];

export default function SmartSizeFinder({ onApplySize }) {
  const [heightCm, setHeightCm] = useState(174);
  const [weightKg, setWeightKg] = useState(64);
  const [fitPref, setFitPref] = useState('tailored');
  const [garmentType, setGarmentType] = useState(GARMENT_TYPES[0]);
  const [applied, setApplied] = useState(false);

  const recommendation = useMemo(() => {
    const bmiProxy = weightKg / ((heightCm / 100) * (heightCm / 100));
    const prefObj = FIT_PREFERENCES.find((p) => p.id === fitPref) || FIT_PREFERENCES[1];
    let index = 1; // 0: XS, 1: S, 2: M, 3: L, 4: XL

    if (bmiProxy < 19.5 && heightCm < 170) index = 0;
    else if (bmiProxy < 21.8 && heightCm < 178) index = 1;
    else if (bmiProxy < 24.5 && heightCm < 185) index = 2;
    else if (bmiProxy < 27.5) index = 3;
    else index = 4;

    const adjustedIndex = Math.min(4, Math.max(0, index + prefObj.offset));
    const sizes = [
      { label: 'XS', eu: 'EU 44 / IT 40', chest: '84–88 cm', waist: '66–70 cm', confidence: '98.7%' },
      { label: 'S', eu: 'EU 46 / IT 42', chest: '89–94 cm', waist: '71–76 cm', confidence: '99.2%' },
      { label: 'M', eu: 'EU 48 / IT 44', chest: '95–100 cm', waist: '77–82 cm', confidence: '99.4%' },
      { label: 'L', eu: 'EU 50 / IT 46', chest: '101–107 cm', waist: '83–89 cm', confidence: '98.9%' },
      { label: 'XL', eu: 'EU 52 / IT 48', chest: '108–114 cm', waist: '90–96 cm', confidence: '98.5%' },
    ];

    return sizes[adjustedIndex];
  }, [heightCm, weightKg, fitPref]);

  const handleSaveProfile = () => {
    setApplied(true);
    if (onApplySize) {
      onApplySize(recommendation.label);
    }
    setTimeout(() => setApplied(false), 3000);
  };

  return (
    <section id="size-finder" className="section section--tinted">
      <div className="container">
        <div className="size-finder">
          {/* Left Controls */}
          <div className="size-finder__controls">
            <p className="section-eyebrow">Precision Calibration</p>
            <h2 className="section-title">
              Smart <em>Size Finder</em>
            </h2>
            <p className="size-finder__intro">
              Eliminate sizing guesswork across Italian, French, and Savile Row
              cuts. Tune your measurements and preferred silhouette drape to lock
              in your personal atelier profile.
            </p>

            <div className="size-finder__form">
              <div className="size-finder__field">
                <label htmlFor="garment-type">Garment Category</label>
                <div className="size-finder__chips">
                  {GARMENT_TYPES.map((type) => (
                    <button
                      key={type}
                      type="button"
                      className={`size-chip ${
                        garmentType === type ? 'size-chip--active' : ''
                      }`}
                      onClick={() => setGarmentType(type)}
                    >
                      {type}
                    </button>
                  ))}
                </div>
              </div>

              <div className="size-finder__sliders">
                <div className="size-slider-box">
                  <div className="size-slider-box__head">
                    <label htmlFor="height-range">Height</label>
                    <span>{heightCm} cm</span>
                  </div>
                  <input
                    id="height-range"
                    type="range"
                    min="152"
                    max="198"
                    value={heightCm}
                    onChange={(e) => setHeightCm(Number(e.target.value))}
                  />
                </div>

                <div className="size-slider-box">
                  <div className="size-slider-box__head">
                    <label htmlFor="weight-range">Weight</label>
                    <span>{weightKg} kg</span>
                  </div>
                  <input
                    id="weight-range"
                    type="range"
                    min="44"
                    max="112"
                    value={weightKg}
                    onChange={(e) => setWeightKg(Number(e.target.value))}
                  />
                </div>
              </div>

              <div className="size-finder__field">
                <label>
                  <SlidersHorizontal size={13} /> Drape Preference
                </label>
                <div className="size-finder__chips">
                  {FIT_PREFERENCES.map((pref) => (
                    <button
                      key={pref.id}
                      type="button"
                      className={`size-chip ${
                        fitPref === pref.id ? 'size-chip--active' : ''
                      }`}
                      onClick={() => setFitPref(pref.id)}
                    >
                      {pref.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Right Live AI Readout Card */}
          <div className="size-finder__result">
            <div className="size-result-card">
              <div className="size-result-card__top">
                <span className="size-result-card__badge">
                  <Sparkles size={13} />
                  AI Size Calibration
                </span>
                <span className="size-result-card__confidence">
                  {recommendation.confidence} Match
                </span>
              </div>

              <div className="size-result-card__main">
                <span className="size-result-card__label">
                  Recommended Size for {garmentType}
                </span>
                <div className="size-result-card__size">
                  {recommendation.label}
                </div>
                <p className="size-result-card__eu">{recommendation.eu}</p>
              </div>

              <div className="size-result-card__specs">
                <div>
                  <span>Ideal Chest</span>
                  <strong>{recommendation.chest}</strong>
                </div>
                <div>
                  <span>Ideal Waist</span>
                  <strong>{recommendation.waist}</strong>
                </div>
                <div>
                  <span>Cut Profile</span>
                  <strong>
                    {FIT_PREFERENCES.find((p) => p.id === fitPref)?.label}
                  </strong>
                </div>
              </div>

              <button
                type="button"
                className="btn btn--gold size-result-card__btn"
                onClick={handleSaveProfile}
              >
                {applied ? (
                  <>
                    <CheckCircle2 size={15} />
                    <span>Saved Size {recommendation.label} to Profile</span>
                  </>
                ) : (
                  <>
                    <Ruler size={15} />
                    <span>Lock Size {recommendation.label} Across Store</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
