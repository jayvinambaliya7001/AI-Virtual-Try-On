import { useState, useEffect } from 'react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import {
  Search,
  User,
  Heart,
  ShoppingBag,
  Sparkles,
  X,
  ArrowUpRight,
} from 'lucide-react';
import { NAV_LINKS } from '../data/homeData';
import './Navbar.css';

export default function Navbar({
  wishlistCount,
  cartCount,
  onOpenSearch,
  onOpenWishlist,
  onOpenCart,
  onOpenAccount,
}) {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const handleScroll = () => setScrolled(window.scrollY > 28);
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  return (
    <header className={`navbar ${scrolled ? 'navbar--scrolled' : ''}`}>
      <div className="navbar__inner container">
        {/* Brand Logo */}
        <Link to="/" className="navbar__brand" aria-label="STYLE AI Home">
          <span className="navbar__brand-mark">
            <Sparkles size={14} strokeWidth={1.75} />
          </span>
          <span className="navbar__brand-text">
            STYLE <span>AI</span>
          </span>
        </Link>

        {/* Primary Desktop Navigation */}
        <nav className="navbar__nav" aria-label="Main navigation">
          {NAV_LINKS.map((item) => (
            <NavLink
              key={item.label}
              to={item.route}
              end={item.route === '/'}
              className={({ isActive }) =>
                `navbar__link ${
                  item.label === 'Virtual Try-On' ? 'navbar__link--ai' : ''
                } ${isActive ? 'navbar__link--active' : ''}`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        {/* Utility Action Icons */}
        <div className="navbar__actions">
          <button
            type="button"
            className="navbar__icon-btn"
            aria-label="Search collection"
            title="Search"
            onClick={onOpenSearch}
          >
            <Search size={18} strokeWidth={1.6} />
          </button>

          <button
            type="button"
            className="navbar__icon-btn"
            aria-label="Account"
            title="Account"
            onClick={onOpenAccount}
          >
            <User size={18} strokeWidth={1.6} />
          </button>

          <button
            type="button"
            className="navbar__icon-btn"
            aria-label={`Wishlist (${wishlistCount} items)`}
            title="Wishlist"
            onClick={onOpenWishlist}
          >
            <Heart size={18} strokeWidth={1.6} />
            {wishlistCount > 0 && (
              <span className="navbar__badge">{wishlistCount}</span>
            )}
          </button>

          <button
            type="button"
            className="navbar__icon-btn navbar__icon-btn--cart"
            aria-label={`Shopping bag (${cartCount} items)`}
            title="Cart"
            onClick={onOpenCart}
          >
            <ShoppingBag size={18} strokeWidth={1.6} />
            {cartCount > 0 && (
              <span className="navbar__badge navbar__badge--gold">
                {cartCount}
              </span>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}

export function SearchOverlay({ isOpen, onClose, products }) {
  const [query, setQuery] = useState('');
  const navigate = useNavigate();

  if (!isOpen) return null;

  const filtered = products.filter(
    (p) =>
      p.name.toLowerCase().includes(query.toLowerCase()) ||
      p.category.toLowerCase().includes(query.toLowerCase()) ||
      p.fabric.toLowerCase().includes(query.toLowerCase())
  );

  return (
    <div className="luxury-modal-backdrop" onClick={onClose}>
      <div
        className="search-overlay"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Search STYLE AI catalog"
      >
        <div className="search-overlay__header">
          <div className="search-overlay__input-wrap">
            <Search size={20} strokeWidth={1.5} className="search-overlay__icon" />
            <input
              type="text"
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search coats, cashmere, menswear, silk gowns..."
              className="search-overlay__input"
            />
          </div>
          <button
            type="button"
            className="search-overlay__close"
            onClick={onClose}
            aria-label="Close search"
          >
            <X size={20} />
          </button>
        </div>

        <div className="search-overlay__results">
          <p className="search-overlay__label">
            {query ? `Matching Pieces (${filtered.length})` : 'Curated Highlights'}
          </p>
          <div className="search-overlay__grid">
            {filtered.slice(0, 6).map((item) => (
              <button
                key={item.id}
                type="button"
                className="search-overlay__item"
                onClick={() => {
                  onClose();
                  navigate(`/product/${item.id}`);
                }}
              >
                <img src={item.image} alt={item.name} />
                <div className="search-overlay__item-info">
                  <span>{item.category}</span>
                  <h4>{item.name}</h4>
                  <p>${item.price.toLocaleString()}</p>
                </div>
                <ArrowUpRight size={16} />
              </button>
            ))}
            {filtered.length === 0 && (
              <p className="search-overlay__empty">
                No pieces match “{query}”. Try searching for silk, cashmere, trench, or blazer.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
