import { useState } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import {
  ArrowLeft,
  Heart,
  ShoppingBag,
  ScanLine,
  Sparkles,
  ShieldCheck,
  ChevronDown,
  Truck,
} from 'lucide-react';
import { useStore } from '../context/useStore';
import ProductCard from '../components/ProductCard';
import './ProductDetailPage.css';

export default function ProductDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const {
    products,
    wishlistIds,
    toggleWishlist,
    addToCart,
    fitProfile,
    setSelectedTryOnProduct,
    showToast,
  } = useStore();

  const product = products.find((p) => p.id === id) || products[0];
  const recommendedSize = product.sizes.includes(fitProfile.size)
    ? fitProfile.size
    : product.sizes[0];

  const [sizePick, setSizePick] = useState({ id: product.id, val: recommendedSize });
  const [colorPick, setColorPick] = useState({ id: product.id, val: product.colors[0] });
  const [openPanel, setOpenPanel] = useState('fit');

  const selectedSize =
    sizePick.id === product.id ? sizePick.val : recommendedSize;
  const selectedColor =
    colorPick.id === product.id ? colorPick.val : product.colors[0];

  const isWishlisted = wishlistIds.includes(product.id);
  const pairedProducts = products
    .filter((p) => p.id !== product.id)
    .slice(0, 4);

  const handleLaunchTryOn = () => {
    setSelectedTryOnProduct(product);
    navigate('/virtual-try-on');
    showToast(`Loaded ${product.name} into Virtual Try-On Studio.`);
  };

  return (
    <div className="pdp-page">
      <div className="container">
        <div className="pdp-breadcrumb">
          <button
            type="button"
            className="pdp-back-btn"
            onClick={() => navigate(-1)}
          >
            <ArrowLeft size={15} />
            <span>Back</span>
          </button>
          <span className="pdp-breadcrumb__trail">
            <Link to="/">Home</Link> /{' '}
            <Link to="/collections">Collections</Link> /{' '}
            <strong>{product.name}</strong>
          </span>
        </div>

        <div className="pdp-grid">
          {/* Left Editorial Visual */}
          <div className="pdp-gallery">
            <div className="pdp-gallery__frame">
              <img src={product.image} alt={product.name} />
              <span className="pdp-gallery__badge">
                <Sparkles size={12} /> {product.badge}
              </span>
            </div>
          </div>

          {/* Right Specifications & Actions */}
          <div className="pdp-info">
            <div className="pdp-info__top">
              <span className="pdp-info__cat">{product.category}</span>
              <span className="pdp-info__sku">SKU · {product.sku}</span>
            </div>

            <h1 className="pdp-info__title">{product.name}</h1>
            <p className="pdp-info__price">${product.price.toLocaleString()}</p>
            <p className="pdp-info__desc">{product.description}</p>

            {/* AI Fit Banner */}
            <div className="pdp-fit-banner">
              <ShieldCheck size={18} />
              <div>
                <strong>AI Size Match: {recommendedSize}</strong>
                <span>
                  Calibrated for your {fitProfile.heightCm} cm / {fitProfile.weightKg} kg{' '}
                  ({fitProfile.fitPref}) profile.
                </span>
              </div>
              <Link to="/virtual-try-on">Calibrate</Link>
            </div>

            {/* Color Swatches */}
            <div className="pdp-option-block">
              <span className="pdp-option-label">Atelier Shade</span>
              <div className="pdp-colors">
                {product.colors.map((c) => (
                  <button
                    key={c}
                    type="button"
                    aria-label={`Select color ${c}`}
                    className={`pdp-color-btn ${
                      selectedColor === c ? 'pdp-color-btn--active' : ''
                    }`}
                    style={{ backgroundColor: c }}
                    onClick={() => setColorPick({ id: product.id, val: c })}
                  />
                ))}
              </div>
            </div>

            {/* Size Selector */}
            <div className="pdp-option-block">
              <div className="pdp-option-head">
                <span className="pdp-option-label">Select Size</span>
                <Link to="/#size-finder" className="pdp-size-link">
                  Smart Size Finder →
                </Link>
              </div>
              <div className="pdp-sizes">
                {product.sizes.map((size) => (
                  <button
                    key={size}
                    type="button"
                    className={`pdp-size-btn ${
                      selectedSize === size ? 'pdp-size-btn--active' : ''
                    }`}
                    onClick={() => setSizePick({ id: product.id, val: size })}
                  >
                    {size}
                  </button>
                ))}
              </div>
            </div>

            {/* Primary CTAs */}
            <div className="pdp-actions">
              <button
                type="button"
                className="btn btn--gold pdp-actions__bag"
                onClick={() => addToCart(product, selectedSize)}
              >
                <ShoppingBag size={16} />
                <span>Add to Atelier Bag</span>
              </button>

              <button
                type="button"
                className="btn btn--outline pdp-actions__vto"
                onClick={handleLaunchTryOn}
              >
                <ScanLine size={16} />
                <span>Try On Digital Twin</span>
              </button>

              <button
                type="button"
                className={`pdp-actions__wish ${
                  isWishlisted ? 'pdp-actions__wish--active' : ''
                }`}
                aria-label="Toggle wishlist"
                onClick={() => toggleWishlist(product.id)}
              >
                <Heart size={18} fill={isWishlisted ? 'currentColor' : 'none'} />
              </button>
            </div>

            {/* Accordions */}
            <div className="pdp-accordions">
              <div className="pdp-acc-item">
                <button
                  type="button"
                  className="pdp-acc-trigger"
                  onClick={() => setOpenPanel(openPanel === 'fit' ? '' : 'fit')}
                >
                  <span>AI Fit Telemetry & Drape</span>
                  <ChevronDown
                    size={16}
                    className={openPanel === 'fit' ? 'rotated' : ''}
                  />
                </button>
                {openPanel === 'fit' && (
                  <div className="pdp-acc-body">
                    <p>{product.fitSummary}</p>
                    <div className="pdp-telemetry-grid">
                      {Object.entries(product.tensionMetrics).map(([k, v]) => (
                        <div key={k}>
                          <span>{k}</span>
                          <strong>{v}</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="pdp-acc-item">
                <button
                  type="button"
                  className="pdp-acc-trigger"
                  onClick={() =>
                    setOpenPanel(openPanel === 'fabric' ? '' : 'fabric')
                  }
                >
                  <span>Composition & Craftsmanship</span>
                  <ChevronDown
                    size={16}
                    className={openPanel === 'fabric' ? 'rotated' : ''}
                  />
                </button>
                {openPanel === 'fabric' && (
                  <div className="pdp-acc-body">
                    <p>Material: {product.fabric}</p>
                    <p>
                      Cut and finished in small numbered batches in Paris with
                      complimentary sleeve and hem tailoring.
                    </p>
                  </div>
                )}
              </div>

              <div className="pdp-acc-item">
                <button
                  type="button"
                  className="pdp-acc-trigger"
                  onClick={() =>
                    setOpenPanel(openPanel === 'delivery' ? '' : 'delivery')
                  }
                >
                  <span>White-Glove Delivery & Returns</span>
                  <ChevronDown
                    size={16}
                    className={openPanel === 'delivery' ? 'rotated' : ''}
                  />
                </button>
                {openPanel === 'delivery' && (
                  <div className="pdp-acc-body">
                    <p className="pdp-delivery-note">
                      <Truck size={15} /> Complimentary 48-hour insured courier in
                      our obsidian garment vault with 30-day private returns.
                    </p>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Complete the Look */}
        <section className="pdp-paired">
          <div className="section-header">
            <div>
              <p className="section-eyebrow">Stylist Pairing</p>
              <h2 className="section-title">
                Complete the <em>Silhouette</em>
              </h2>
            </div>
          </div>
          <div className="products-grid">
            {pairedProducts.map((item) => (
              <ProductCard
                key={item.id}
                product={item}
                onPreviewTryOn={(p) => {
                  setSelectedTryOnProduct(p);
                  navigate('/virtual-try-on');
                }}
              />
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
