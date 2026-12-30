import { Link, useNavigate } from 'react-router-dom';
import { User, Ruler, Heart, Sparkles, ArrowRight, LogOut, Bookmark } from 'lucide-react';
import { useStore } from '../context/useStore';
import { useAvatar } from '../context/useAvatar';
import ProductCard from '../components/ProductCard';
import './AccountPage.css';

const SAMPLE_ORDERS = [
  {
    id: 'ORD-2026-8841',
    date: '12 Dec 2026',
    status: 'Delivered · Paris Vault',
    item: 'Aurelia Silk-Wool Trench (Size S)',
    total: 1480,
  },
  {
    id: 'ORD-2026-8619',
    date: '28 Nov 2026',
    status: 'Tailoring Complete',
    item: 'Elysian Bias-Cut Satin Gown (Size XS)',
    total: 1890,
  },
];

export default function AccountPage() {
  const navigate = useNavigate();
  const {
    fitProfile,
    updateFitProfile,
    wishlistProducts,
    setSelectedTryOnProduct,
    showToast,
  } = useStore();
  const {
    userAccount,
    requireAuthForAction,
    signOut,
    personalAvatar,
    savedOutfits,
  } = useAvatar();

  return (
    <div className="account-page">
      <div className="container">
        <header className="account-header">
          <div>
            <p className="section-eyebrow">Private Client Atelier</p>
            <h1 className="catalog-hero__title">
              {userAccount ? (
                <>
                  {userAccount.name} <em>Atelier</em>
                </>
              ) : (
                <>
                  Guest <em>Client</em>
                </>
              )}
            </h1>
            <p className="catalog-hero__subtitle">
              {userAccount
                ? `Signed in as ${userAccount.email} · Personal 3D Avatar & Lookbook Synced`
                : 'Browsing as Guest — sign in anytime to save your personal 3D avatar, body measurements, and outfits.'}
            </p>
          </div>
          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
            {userAccount ? (
              <button type="button" className="btn btn--outline" onClick={signOut}>
                <LogOut size={15} />
                <span>Sign Out</span>
              </button>
            ) : (
              <button
                type="button"
                className="btn btn--outline"
                onClick={() =>
                  requireAuthForAction(
                    'Sign in or create a free STYLE AI account to save your personal 3D avatar and outfits.',
                    () => showToast('Signed in to STYLE AI.')
                  )
                }
              >
                <User size={15} />
                <span>Sign In / Create Account</span>
              </button>
            )}
            <Link
              to="/virtual-try-on"
              className="btn btn--gold"
            >
              <Sparkles size={15} />
              <span>Launch 3D Studio</span>
            </Link>
          </div>
        </header>

        <div className="account-grid">
          {/* Biometric Fit Profile Card */}
          <section className="account-card">
            <div className="account-card__head">
              <Ruler size={18} />
              <h2>Calibrated AI Fit Profile</h2>
            </div>

            <div className="account-fit-summary">
              <div>
                <span>Locked Atelier Size</span>
                <strong>{fitProfile.size}</strong>
              </div>
              <div>
                <span>Height</span>
                <strong>{fitProfile.heightCm} cm</strong>
              </div>
              <div>
                <span>Weight</span>
                <strong>{fitProfile.weightKg} kg</strong>
              </div>
              <div>
                <span>Drape</span>
                <strong style={{ textTransform: 'capitalize' }}>
                  {fitProfile.fitPref}
                </strong>
              </div>
            </div>

            <div className="account-quick-sizes">
              <span>Quick Override Preferred Size:</span>
              <div>
                {['XS', 'S', 'M', 'L', 'XL'].map((s) => (
                  <button
                    key={s}
                    type="button"
                    className={`pdp-size-btn ${
                      fitProfile.size === s ? 'pdp-size-btn--active' : ''
                    }`}
                    onClick={() => updateFitProfile({ size: s })}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>

            <Link
              to={personalAvatar ? '/body-measurements' : '/create-avatar'}
              className="account-card__link"
            >
              {personalAvatar
                ? 'Edit Personal Avatar Measurements'
                : 'Create Personal 3D Avatar'}{' '}
              <ArrowRight size={14} />
            </Link>
          </section>

          {/* Recent Atelier Orders & Saved Outfits */}
          <section className="account-card">
            <div className="account-card__head">
              <Bookmark size={18} />
              <h2>Saved Outfits & Orders ({savedOutfits.length})</h2>
            </div>

            <div className="account-orders">
              {savedOutfits.slice(0, 2).map((look) => (
                <div key={look.id} className="account-order-row">
                  <div>
                    <span className="account-order-id">SAVED LOOK · {look.avatarType.toUpperCase()}</span>
                    <h4>{look.garment.name} ({look.color.name})</h4>
                    <p>Size {look.size}</p>
                  </div>
                  <strong>${look.garment.price.toLocaleString()}</strong>
                </div>
              ))}
              {SAMPLE_ORDERS.map((ord) => (
                <div key={ord.id} className="account-order-row">
                  <div>
                    <span className="account-order-id">{ord.id}</span>
                    <h4>{ord.item}</h4>
                    <p>
                      {ord.date} · {ord.status}
                    </p>
                  </div>
                  <strong>${ord.total.toLocaleString()}</strong>
                </div>
              ))}
            </div>

            <div className="account-member-note">
              <User size={15} />
              <span>
                Your dedicated Paris stylist responds within 15 minutes for
                bespoke hem adjustments.
              </span>
            </div>
          </section>
        </div>

        {/* Saved Wishlist Grid */}
        <section className="account-wishlist">
          <div className="section-header">
            <div>
              <p className="section-eyebrow">
                <Heart size={12} /> Curated Archive
              </p>
              <h2 className="section-title">
                Saved <em>Wishlist</em> ({wishlistProducts.length})
              </h2>
            </div>
            <Link to="/collections" className="btn btn--outline">
              Explore All Capsules
            </Link>
          </div>

          {wishlistProducts.length > 0 ? (
            <div className="products-grid">
              {wishlistProducts.map((product) => (
                <ProductCard
                  key={product.id}
                  product={product}
                  onPreviewTryOn={(p) => {
                    setSelectedTryOnProduct(p);
                    navigate('/virtual-try-on');
                    showToast(`Loaded ${p.name} into Virtual Try-On Studio.`);
                  }}
                />
              ))}
            </div>
          ) : (
            <div className="catalog-empty">
              <h3>Your Wishlist Is Empty</h3>
              <p>Browse our seasonal capsules to save looks for your next fitting.</p>
              <Link to="/collections" className="btn btn--gold">
                Browse Collections
              </Link>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
