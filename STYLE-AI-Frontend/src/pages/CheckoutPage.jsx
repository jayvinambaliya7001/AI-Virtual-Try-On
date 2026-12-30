import { useState } from 'react';
import { Link } from 'react-router-dom';
import { CheckCircle2, ShieldCheck, Lock, Sparkles, Trash2 } from 'lucide-react';
import { useStore } from '../context/useStore';
import './CheckoutPage.css';

export default function CheckoutPage() {
  const {
    cartItems,
    cartSubtotal,
    updateCartQty,
    removeCartItem,
    clearCart,
    showToast,
  } = useStore();

  const [orderComplete, setOrderComplete] = useState(false);
  const [deliveryMethod, setDeliveryMethod] = useState('express');
  const [form, setForm] = useState({
    fullName: 'Claire Beaumont',
    email: 'claire.beaumont@atelier-client.com',
    address: '24 Rue du Faubourg Saint-Honoré',
    city: 'Paris',
    postalCode: '75008',
    country: 'France',
  });

  const handlePlaceOrder = (e) => {
    e.preventDefault();
    if (cartItems.length === 0) return;
    setOrderComplete(true);
    clearCart();
    showToast('Atelier order confirmed. Preparing garment vault.');
  };

  if (orderComplete) {
    return (
      <div className="checkout-page">
        <div className="container">
          <div className="checkout-success">
            <div className="checkout-success__icon">
              <CheckCircle2 size={36} />
            </div>
            <p className="section-eyebrow">Atelier Confirmation</p>
            <h1 className="catalog-hero__title">
              Your Pieces Are <em>Reserved</em>
            </h1>
            <p className="checkout-success__desc">
              Confirmation dispatched to <strong>{form.email}</strong>. Our Paris
              tailoring desk is calibrating your garments prior to white-glove
              express courier dispatch.
            </p>
            <div className="checkout-success__actions">
              <Link to="/collections" className="btn btn--gold">
                Continue Exploring Capsules
              </Link>
              <Link to="/account" className="btn btn--outline">
                View Client Atelier
              </Link>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="checkout-page">
      <div className="container">
        <header className="checkout-head">
          <p className="section-eyebrow">Private Checkout</p>
          <h1 className="catalog-hero__title">
            Atelier <em>Bag & Dispatch</em>
          </h1>
        </header>

        {cartItems.length === 0 ? (
          <div className="catalog-empty">
            <h3>Your Atelier Bag Is Empty</h3>
            <p>Select tailored pieces from our curated collections to begin checkout.</p>
            <Link to="/collections" className="btn btn--gold">
              Explore Collections
            </Link>
          </div>
        ) : (
          <div className="checkout-grid">
            {/* Left Form */}
            <form className="checkout-form" onSubmit={handlePlaceOrder}>
              <div className="checkout-panel">
                <h2>1. White-Glove Delivery Address</h2>
                <div className="checkout-fields">
                  <label>
                    <span>Full Name</span>
                    <input
                      required
                      type="text"
                      value={form.fullName}
                      onChange={(e) =>
                        setForm({ ...form, fullName: e.target.value })
                      }
                    />
                  </label>
                  <label>
                    <span>Email Address</span>
                    <input
                      required
                      type="email"
                      value={form.email}
                      onChange={(e) => setForm({ ...form, email: e.target.value })}
                    />
                  </label>
                  <label className="checkout-field--full">
                    <span>Street Address</span>
                    <input
                      required
                      type="text"
                      value={form.address}
                      onChange={(e) =>
                        setForm({ ...form, address: e.target.value })
                      }
                    />
                  </label>
                  <label>
                    <span>City</span>
                    <input
                      required
                      type="text"
                      value={form.city}
                      onChange={(e) => setForm({ ...form, city: e.target.value })}
                    />
                  </label>
                  <label>
                    <span>Postal Code</span>
                    <input
                      required
                      type="text"
                      value={form.postalCode}
                      onChange={(e) =>
                        setForm({ ...form, postalCode: e.target.value })
                      }
                    />
                  </label>
                </div>
              </div>

              <div className="checkout-panel">
                <h2>2. Courier & Packaging</h2>
                <div className="checkout-delivery-opts">
                  <button
                    type="button"
                    className={`checkout-del-opt ${
                      deliveryMethod === 'express'
                        ? 'checkout-del-opt--active'
                        : ''
                    }`}
                    onClick={() => setDeliveryMethod('express')}
                  >
                    <div>
                      <strong>48h White-Glove Air Courier</strong>
                      <span>Obsidian garment vault · Insured signature</span>
                    </div>
                    <span>Complimentary</span>
                  </button>

                  <button
                    type="button"
                    className={`checkout-del-opt ${
                      deliveryMethod === 'atelier'
                        ? 'checkout-del-opt--active'
                        : ''
                    }`}
                    onClick={() => setDeliveryMethod('atelier')}
                  >
                    <div>
                      <strong>Private Paris Salon Fitting</strong>
                      <span>Try on with lead tailor · 24 Rue Saint-Honoré</span>
                    </div>
                    <span>Complimentary</span>
                  </button>
                </div>
              </div>

              <button type="submit" className="btn btn--gold checkout-submit">
                <Lock size={15} />
                <span>Confirm Atelier Order · ${cartSubtotal.toLocaleString()}</span>
              </button>
            </form>

            {/* Right Order Summary */}
            <aside className="checkout-summary">
              <div className="checkout-panel">
                <h2>Order Summary ({cartItems.reduce((s, i) => s + i.qty, 0)})</h2>
                <div className="checkout-items">
                  {cartItems.map((item) => (
                    <div
                      key={`${item.id}-${item.size}`}
                      className="checkout-item"
                    >
                      <img src={item.image} alt={item.name} />
                      <div className="checkout-item__info">
                        <h4>{item.name}</h4>
                        <span>
                          Size {item.size} · ${item.price.toLocaleString()}
                        </span>
                        <div className="drawer-item__qty">
                          <button
                            type="button"
                            onClick={() => updateCartQty(item.id, item.size, -1)}
                          >
                            -
                          </button>
                          <span>{item.qty}</span>
                          <button
                            type="button"
                            onClick={() => updateCartQty(item.id, item.size, 1)}
                          >
                            +
                          </button>
                        </div>
                      </div>
                      <button
                        type="button"
                        className="drawer-item__remove"
                        onClick={() => removeCartItem(item.id, item.size)}
                        aria-label="Remove item"
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  ))}
                </div>

                <div className="checkout-totals">
                  <div>
                    <span>Subtotal</span>
                    <span>${cartSubtotal.toLocaleString()}</span>
                  </div>
                  <div>
                    <span>White-Glove Vault Delivery</span>
                    <span>Complimentary</span>
                  </div>
                  <div className="checkout-totals__final">
                    <span>Total</span>
                    <strong>${cartSubtotal.toLocaleString()}</strong>
                  </div>
                </div>

                <div className="checkout-guarantee">
                  <ShieldCheck size={16} />
                  <span>
                    Backed by STYLE AI Fit Guarantee & complimentary hem
                    adjustments.
                  </span>
                </div>
                <div className="checkout-guarantee">
                  <Sparkles size={16} />
                  <span>Numbered luxury edition certificate included.</span>
                </div>
              </div>
            </aside>
          </div>
        )}
      </div>
    </div>
  );
}
