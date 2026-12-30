import { ArrowUpRight } from 'lucide-react';
import { CATEGORIES } from '../data/homeData';
import './CategorySection.css';

export default function CategorySection({ onSelectCategory }) {
  return (
    <section id="categories" className="section">
      <div className="container">
        <div className="section-header">
          <div>
            <p className="section-eyebrow">Curated Houses</p>
            <h2 className="section-title">
              Shop by <em>Category</em>
            </h2>
          </div>
          <p className="section-subtitle">
            Architectural tailoring, fluid eveningwear, and Italian leather
            craft—organized into four signature ateliers for effortless discovery.
          </p>
        </div>

        <div className="category-grid">
          {CATEGORIES.map((cat) => (
            <article
              key={cat.id}
              className="category-card"
              onClick={() => onSelectCategory(cat.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectCategory(cat.id);
                }
              }}
            >
              <div className="category-card__media">
                <img
                  src={cat.image}
                  alt={cat.title}
                  className="category-card__img"
                  loading="lazy"
                />
                <div className="category-card__overlay" />
              </div>

              <div className="category-card__top">
                <span className="category-card__tag">{cat.tag}</span>
                <span className="category-card__arrow" aria-hidden="true">
                  <ArrowUpRight size={17} />
                </span>
              </div>

              <div className="category-card__body">
                <span className="category-card__count">{cat.itemCount}</span>
                <h3 className="category-card__title">{cat.title}</h3>
                <p className="category-card__subtitle">{cat.subtitle}</p>
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
