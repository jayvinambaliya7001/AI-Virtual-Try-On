import { HOW_IT_WORKS_STEPS } from '../data/homeData';
import './HowItWorks.css';

export default function HowItWorks() {
  return (
    <section id="how-it-works" className="section">
      <div className="container">
        <div className="section-header section-header--center">
          <p className="section-eyebrow">The STYLE AI Method</p>
          <h2 className="section-title">
            How It <em>Works</em>
          </h2>
          <p className="section-subtitle">
            Four seamless steps bridging private-client Parisian couture with
            neural body-proportion intelligence.
          </p>
        </div>

        <div className="steps-grid">
          {HOW_IT_WORKS_STEPS.map((item) => (
            <article key={item.step} className="step-card">
              <div className="step-card__head">
                <span className="step-card__num">{item.step}</span>
                <span className="step-card__metric">{item.metric}</span>
              </div>

              <h3 className="step-card__title">{item.title}</h3>
              <p className="step-card__desc">{item.description}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
