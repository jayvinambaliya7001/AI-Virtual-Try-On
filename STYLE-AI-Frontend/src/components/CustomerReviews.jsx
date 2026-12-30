import { Star, ShieldCheck, Quote } from 'lucide-react';
import { CUSTOMER_REVIEWS } from '../data/homeData';
import './CustomerReviews.css';

export default function CustomerReviews() {
  return (
    <section id="reviews" className="section">
      <div className="container">
        <div className="section-header">
          <div>
            <p className="section-eyebrow">Clientele Notes</p>
            <h2 className="section-title">
              Customer <em>Reviews</em>
            </h2>
          </div>
          <p className="section-subtitle">
            Verified impressions from private clients experiencing STYLE AI
            sizing accuracy and atelier craftsmanship worldwide.
          </p>
        </div>

        <div className="reviews-grid">
          {CUSTOMER_REVIEWS.map((review) => (
            <article key={review.id} className="review-card">
              <div className="review-card__top">
                <div className="review-card__stars" aria-label={`${review.rating} out of 5 stars`}>
                  {Array.from({ length: review.rating }).map((_, idx) => (
                    <Star key={idx} size={14} fill="currentColor" />
                  ))}
                </div>
                <Quote size={20} className="review-card__quote-icon" />
              </div>

              <p className="review-card__text">“{review.quote}”</p>

              <div className="review-card__fit-tag">
                <ShieldCheck size={14} />
                <span>{review.verifiedFit}</span>
              </div>

              <div className="review-card__footer">
                <div>
                  <h4 className="review-card__name">{review.name}</h4>
                  <p className="review-card__role">
                    {review.role} · {review.location}
                  </p>
                </div>
                <span className="review-card__piece">{review.purchased}</span>
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
