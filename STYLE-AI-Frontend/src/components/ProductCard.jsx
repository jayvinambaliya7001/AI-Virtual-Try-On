import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Heart, ShoppingBag, ScanLine, Sparkles } from 'lucide-react';
import { useStore } from '../context/useStore';
import './TrendingProducts.css';

export default function ProductCard({ product, onPreviewTryOn }) {
  const { wishlistIds, toggleWishlist, addToCart, fitProfile } = useStore();
  const defaultSize = product.sizes.includes(fitProfile.size)
    ? fitProfile.size
    : product.sizes[0];
  const [activeSize, setActiveSize] = useState(defaultSize);
  const isWishlisted = wishlistIds.includes(product.id);

  return (
    <article className="product-card">
      <div className="product-card__media">
        <Link to={`/product/${product.id}`} className="product-card__media-link">
          <img
            src={product.image}
            alt={product.name}
            className="product-card__img"
            loading="lazy"
          />
          <div className="product-card__media-scrim" />
        </Link>

        <span className="product-card__badge">
          <Sparkles size={11} />
          {product.badge}
        </span>

        <button
          type="button"
          className={`product-card__wish ${
            isWishlisted ? 'product-card__wish--active' : ''
          }`}
          aria-label={isWishlisted ? 'Remove from wishlist' : 'Add to wishlist'}
          onClick={() => toggleWishlist(product.id)}
        >
          <Heart size={16} fill={isWishlisted ? 'currentColor' : 'none'} />
        </button>

        <div className="product-card__hover-actions">
          <button
            type="button"
            className="product-card__tryon-btn"
            onClick={() => onPreviewTryOn(product)}
          >
            <ScanLine size={14} />
            <span>Virtual Try-On</span>
          </button>
        </div>
      </div>

      <div className="product-card__body">
        <div className="product-card__meta">
          <span className="product-card__category">{product.category}</span>
          <div className="product-card__swatches">
            {product.colors.map((c) => (
              <span
                key={c}
                className="product-card__swatch"
                style={{ backgroundColor: c }}
              />
            ))}
          </div>
        </div>

        <Link to={`/product/${product.id}`} className="product-card__title-link">
          <h3 className="product-card__title">{product.name}</h3>
        </Link>
        <p className="product-card__fabric">{product.fabric}</p>

        <div className="product-card__sizes">
          {product.sizes.map((size) => (
            <button
              key={size}
              type="button"
              className={`product-card__size-btn ${
                activeSize === size ? 'product-card__size-btn--active' : ''
              }`}
              onClick={() => setActiveSize(size)}
            >
              {size}
            </button>
          ))}
        </div>

        <div className="product-card__footer">
          <span className="product-card__price">
            ${product.price.toLocaleString()}
          </span>

          <button
            type="button"
            className="product-card__add-btn"
            onClick={() => addToCart(product, activeSize)}
          >
            <ShoppingBag size={14} />
            <span>Add to Bag</span>
          </button>
        </div>
      </div>
    </article>
  );
}
