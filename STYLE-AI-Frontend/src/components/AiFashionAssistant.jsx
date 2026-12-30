import { useState } from 'react';
import { Sparkles, Send, ShoppingBag, MessageSquare } from 'lucide-react';
import { AI_ASSISTANT_PRESETS, TRENDING_PRODUCTS } from '../data/homeData';
import './AiFashionAssistant.css';

export default function AiFashionAssistant({ onAddToCart }) {
  const [activePreset, setActivePreset] = useState(AI_ASSISTANT_PRESETS[0]);
  const [customInput, setCustomInput] = useState('');
  const [customResponse, setCustomResponse] = useState(null);

  const displayed = customResponse || activePreset;
  const recommendedProducts = TRENDING_PRODUCTS.filter((p) =>
    displayed.recommendedIds.includes(p.id)
  );

  const handleSubmit = (e) => {
    e.preventDefault();
    const q = customInput.trim();
    if (!q) return;

    const lower = q.toLowerCase();
    let matched = AI_ASSISTANT_PRESETS[0];
    if (lower.includes('suit') || lower.includes('work') || lower.includes('men') || lower.includes('blazer')) {
      matched = AI_ASSISTANT_PRESETS[1];
    } else if (lower.includes('coat') || lower.includes('winter') || lower.includes('cold') || lower.includes('jacket')) {
      matched = AI_ASSISTANT_PRESETS[2];
    }

    setCustomResponse({
      prompt: q,
      reply: `Curated for “${q}”: ${matched.reply}`,
      recommendedIds: matched.recommendedIds,
      fitNote: matched.fitNote,
    });
    setCustomInput('');
  };

  return (
    <section id="ai-assistant" className="section section--tinted">
      <div className="container">
        <div className="assistant-shell">
          {/* Left Concierge Intro & Prompt Selector */}
          <div className="assistant-shell__left">
            <p className="section-eyebrow">Private Stylist</p>
            <h2 className="section-title">
              AI Fashion <em>Assistant</em>
            </h2>
            <p className="assistant-shell__desc">
              Describe your destination, dress code, or silhouette mood. Our
              editorial stylist composes cohesive black-and-gold ensembles with
              tailored fit guidance.
            </p>

            <div className="assistant-prompts">
              <span className="assistant-prompts__label">
                Select an Editorial Brief:
              </span>
              {AI_ASSISTANT_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className={`assistant-prompt-btn ${
                    !customResponse && activePreset.id === preset.id
                      ? 'assistant-prompt-btn--active'
                      : ''
                  }`}
                  onClick={() => {
                    setCustomResponse(null);
                    setActivePreset(preset);
                  }}
                >
                  <MessageSquare size={14} />
                  <span>{preset.prompt}</span>
                </button>
              ))}
            </div>

            <form className="assistant-input-bar" onSubmit={handleSubmit}>
              <input
                type="text"
                value={customInput}
                onChange={(e) => setCustomInput(e.target.value)}
                placeholder="Ask e.g. 'Minimalist winter coat for Paris evening'..."
                aria-label="Ask AI Fashion Assistant"
              />
              <button type="submit" aria-label="Submit styling brief">
                <Send size={16} />
              </button>
            </form>
          </div>

          {/* Right Live Styling Console */}
          <div className="assistant-console">
            <div className="assistant-console__header">
              <div className="assistant-console__identity">
                <span className="assistant-console__dot" />
                <span>STYLE AI Concierge · Online</span>
              </div>
              <span className="assistant-console__tag">
                <Sparkles size={12} /> Atelier Edit
              </span>
            </div>

            <div className="assistant-console__bubble assistant-console__bubble--user">
              <span>Your Brief</span>
              <p>{displayed.prompt}</p>
            </div>

            <div className="assistant-console__bubble assistant-console__bubble--ai">
              <span>Stylist Recommendation</span>
              <p>{displayed.reply}</p>
              <small>{displayed.fitNote}</small>
            </div>

            <div className="assistant-console__picks">
              {recommendedProducts.map((item) => (
                <div key={item.id} className="assistant-pick">
                  <img src={item.image} alt={item.name} />
                  <div className="assistant-pick__info">
                    <h5>{item.name}</h5>
                    <span>${item.price.toLocaleString()}</span>
                  </div>
                  <button
                    type="button"
                    className="assistant-pick__add"
                    onClick={() => onAddToCart(item, item.sizes[0])}
                    aria-label={`Add ${item.name} to bag`}
                    title="Add to Bag"
                  >
                    <ShoppingBag size={14} />
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
