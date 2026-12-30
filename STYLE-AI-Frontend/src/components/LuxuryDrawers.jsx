import { useNavigate } from 'react-router-dom';
import { X, Trash2, ShoppingBag, Heart, Sparkles, User, Ruler, ArrowRight } from 'lucide-react';
import './LuxuryDrawers.css';

export function CartDrawer({
  isOpen,
  onClose,
  items,
  onUpdateQty,
  onRemoveItem,
}) {
  const navigate = useNavigate();
  if (!isOpen) return null;

  const subtotal = items.reduce((acc, item) => acc + item.price * item.qty, 0);

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
        aria-label="Shopping bag"
      >
        <div className="drawer-panel__head">
          <div className="drawer-panel__title">
            <ShoppingBag size={18} />
            <h3>Your Atelier Bag ({items.reduce((s, i) => s + i.qty, 0)})</h3>
          </div>
          <button type="button" onClick={onClose} aria-label="Close bag">
            <X size={20} />
          </button>
        </div>

        <div className="drawer-panel__body">
          {items.length === 0 ? (
            <div className="drawer-empty">
              <Sparkles size={24} />
              <p>Your atelier bag is currently empty.</p>
              <span>Explore trending silhouettes or ask the AI Fashion Assistant to curate a look.</span>
            </div>
          ) : (
            <div className="drawer-list">
              {items.map((item) => (
                <div key={`${item.id}-${item.size}`} className="drawer-item">
                  <img src={item.image} alt={item.name} />
                  <div className="drawer-item__info">
                    <h4>{item.name}</h4>
                    <p>Size: {item.size} · ${item.price.toLocaleString()}</p>
                    <div className="drawer-item__qty">
                      <button
                        type="button"
                        onClick={() => onUpdateQty(item.id, item.size, -1)}
                        aria-label="Decrease quantity"
                      >
                        -
                      </button>
                      <span>{item.qty}</span>
                      <button
                        type="button"
                        onClick={() => onUpdateQty(item.id, item.size, 1)}
                        aria-label="Increase quantity"
                      >
                        +
                      </button>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="drawer-item__remove"
                    onClick={() => onRemoveItem(item.id, item.size)}
                    aria-label="Remove item"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {items.length > 0 && (
          <div className="drawer-panel__foot">
            <div className="drawer-subtotal">
              <span>Estimated Total</span>
              <strong>${subtotal.toLocaleString()}</strong>
            </div>
            <button
              type="button"
              className="btn btn--gold drawer-checkout-btn"
              onClick={() => {
                onClose();
                navigate('/checkout');
              }}
            >
              <span>Proceed to Private Checkout</span>
              <ArrowRight size={15} />
            </button>
          </div>
        )}
      </aside>
    </div>
  );
}

export function WishlistDrawer({
  isOpen,
  onClose,
  items,
  onMoveToCart,
  onRemove,
}) {
  if (!isOpen) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
        aria-label="Wishlist"
      >
        <div className="drawer-panel__head">
          <div className="drawer-panel__title">
            <Heart size={18} />
            <h3>Saved Wishlist ({items.length})</h3>
          </div>
          <button type="button" onClick={onClose} aria-label="Close wishlist">
            <X size={20} />
          </button>
        </div>

        <div className="drawer-panel__body">
          {items.length === 0 ? (
            <div className="drawer-empty">
              <Heart size={24} />
              <p>No saved pieces yet.</p>
              <span>Tap the heart icon on any runway piece to curate your private wishlist.</span>
            </div>
          ) : (
            <div className="drawer-list">
              {items.map((item) => (
                <div key={item.id} className="drawer-item">
                  <img src={item.image} alt={item.name} />
                  <div className="drawer-item__info">
                    <h4>{item.name}</h4>
                    <p>${item.price.toLocaleString()}</p>
                    <button
                      type="button"
                      className="drawer-move-btn"
                      onClick={() => onMoveToCart(item)}
                    >
                      Move to Bag
                    </button>
                  </div>
                  <button
                    type="button"
                    className="drawer-item__remove"
                    onClick={() => onRemove(item.id)}
                    aria-label="Remove from wishlist"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}

export function AccountModal({ isOpen, onClose, savedSize }) {
  const navigate = useNavigate();
  if (!isOpen) return null;

  return (
    <div className="luxury-modal-backdrop" onClick={onClose}>
      <div
        className="account-modal"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Client Atelier Account"
      >
        <div className="account-modal__head">
          <div className="account-modal__title">
            <User size={18} />
            <h3>Private Client Profile</h3>
          </div>
          <button type="button" onClick={onClose} aria-label="Close account modal">
            <X size={18} />
          </button>
        </div>

        <div className="account-modal__body">
          <div className="account-modal__card">
            <span className="account-modal__badge">Atelier Tier · Gold Member</span>
            <h4>Claire Beaumont</h4>
            <p>claire.beaumont@atelier-client.com</p>
          </div>

          <div className="account-modal__fit">
            <Ruler size={16} />
            <div>
              <span>Calibrated AI Fit Profile</span>
              <strong>
                {savedSize ? `Locked Size ${savedSize}` : 'Size S · Atelier Tailored'}
              </strong>
            </div>
          </div>

          <button
            type="button"
            className="btn btn--gold"
            onClick={() => {
              onClose();
              navigate('/account');
            }}
          >
            <span>Open Full Client Atelier</span>
            <ArrowRight size={15} />
          </button>
        </div>
      </div>
    </div>
  );
}
