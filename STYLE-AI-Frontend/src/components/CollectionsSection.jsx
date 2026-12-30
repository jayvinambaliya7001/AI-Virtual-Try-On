import { useState } from 'react';
import { ArrowRight, Sparkles } from 'lucide-react';
import { EXCLUSIVE_COLLECTIONS } from '../data/homeData';
import './CollectionsSection.css';

export default function CollectionsSection({ onExploreCollection }) {
  const [activeId, setActiveId] = useState(EXCLUSIVE_COLLECTIONS[0].id);

  return (
    <section id="collections" className="section section--tinted">
      <div className="container">
        <div className="section-header">
          <div>
            <p className="section-eyebrow">10 Signature Chapters</p>
            <h2 className="section-title">
              Exclusive <em>Collections</em>
            </h2>
          </div>
          <p className="section-subtitle">
            Ten seasonal capsules crafted in limited numbered runs—from Savile
            Row double-breasted suiting to liquid Como silk eveningwear.
          </p>
        </div>

        <div className="collections-grid">
          {EXCLUSIVE_COLLECTIONS.map((col) => {
            const isActive = activeId === col.id;
            return (
              <article
                key={col.id}
                className={`collection-card ${isActive ? 'collection-card--active' : ''}`}
                onMouseEnter={() => setActiveId(col.id)}
                onClick={() => onExploreCollection(col)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onExploreCollection(col);
                  }
                }}
              >
                <div className="collection-card__media">
                  <img
                    src={col.image}
                    alt={col.title}
                    className="collection-card__img"
                    loading="lazy"
                  />
                  <div className="collection-card__scrim" />
                </div>

                <div className="collection-card__header">
                  <span className="collection-card__num">{col.number}</span>
                  <span className="collection-card__pieces">{col.pieces}</span>
                </div>

                <div className="collection-card__footer">
                  <h3 className="collection-card__title">{col.title}</h3>
                  <p className="collection-card__sub">{col.subtitle}</p>
                  <span className="collection-card__cta">
                    <Sparkles size={12} />
                    <span>Explore Capsule</span>
                    <ArrowRight size={13} />
                  </span>
                </div>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}
