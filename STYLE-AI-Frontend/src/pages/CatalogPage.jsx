import { useState, useMemo } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { SlidersHorizontal, Sparkles, RotateCcw } from 'lucide-react';
import { EXCLUSIVE_COLLECTIONS } from '../data/homeData';
import { useStore } from '../context/useStore';
import ProductCard from '../components/ProductCard';
import './CatalogPage.css';

const PAGE_CONFIG = {
  men: {
    eyebrow: 'Savile Atelier · Menswear',
    title: 'Menswear',
    accent: 'Tailoring',
    subtitle:
      'Double-breasted Super 160s suiting, unstructured resort linen, and architectural outerwear proportioned with neural precision.',
  },
  women: {
    eyebrow: 'Paris Couture · Womenswear',
    title: "Women's",
    accent: 'Couture',
    subtitle:
      'Bias-cut Como silk, structured cashmere capes, and evening silhouettes calibrated to move effortlessly with your frame.',
  },
  'new-arrivals': {
    eyebrow: 'Autumn / Winter 2026 Drop',
    title: 'New',
    accent: 'Arrivals',
    subtitle:
      'Freshly numbered pieces arriving from our Paris and Milan ateliers—ready for instant AI Fit calibration.',
  },
  collections: {
    eyebrow: '10 Signature Chapters',
    title: 'Exclusive',
    accent: 'Collections',
    subtitle:
      'Explore all ten curated seasonal capsules in full, from Obsidian Atelier tailoring to Heritage 18k eyewear.',
  },
};

export default function CatalogPage({ mode = 'collections' }) {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const { products, setSelectedTryOnProduct, showToast } = useStore();

  const selectedCapsule = searchParams.get('capsule') || 'all';
  const catParam = searchParams.get('category');
  const urlCategory =
    catParam === 'outerwear'
      ? 'Outerwear'
      : catParam === 'accessories'
        ? 'Leather Goods'
        : null;

  const [categoryOverride, setCategoryOverride] = useState(null);
  const [selectedSize, setSelectedSize] = useState('All');
  const [sortBy, setSortBy] = useState('featured');

  const selectedCategory =
    categoryOverride && categoryOverride.mode === mode
      ? categoryOverride.value
      : urlCategory || 'All';

  const config = PAGE_CONFIG[mode] || PAGE_CONFIG.collections;

  const baseProducts = useMemo(() => {
    if (mode === 'men') {
      return products.filter((p) => p.gender === 'men' || p.gender === 'unisex');
    }
    if (mode === 'women') {
      return products.filter((p) => p.gender === 'women' || p.gender === 'unisex');
    }
    if (mode === 'new-arrivals') {
      return products.filter((p) => p.isNewArrival);
    }
    return products;
  }, [mode, products]);

  const categories = useMemo(() => {
    const unique = Array.from(new Set(baseProducts.map((p) => p.category)));
    return ['All', ...unique];
  }, [baseProducts]);

  const sizes = ['All', 'XS', 'S', 'M', 'L', 'XL', 'One Size'];

  const filteredProducts = useMemo(() => {
    let list = [...baseProducts];

    if (selectedCategory !== 'All') {
      list = list.filter((p) => p.category === selectedCategory);
    }
    if (mode === 'collections' && selectedCapsule !== 'all') {
      list = list.filter((p) => p.collectionId === selectedCapsule);
    }
    if (selectedSize !== 'All') {
      list = list.filter((p) => p.sizes.includes(selectedSize));
    }

    if (sortBy === 'price-asc') {
      list.sort((a, b) => a.price - b.price);
    } else if (sortBy === 'price-desc') {
      list.sort((a, b) => b.price - a.price);
    }

    return list;
  }, [baseProducts, selectedCategory, mode, selectedCapsule, selectedSize, sortBy]);

  const handleCapsuleClick = (id) => {
    if (id === 'all') {
      setSearchParams({});
    } else {
      setSearchParams({ capsule: id });
    }
  };

  const resetFilters = () => {
    setCategoryOverride(null);
    setSelectedSize('All');
    setSortBy('featured');
    setSearchParams({});
  };

  const handlePreviewTryOn = (product) => {
    setSelectedTryOnProduct(product);
    navigate('/virtual-try-on');
    showToast(`Loaded ${product.name} into Virtual Try-On Studio.`);
  };

  return (
    <div className="catalog-page">
      {/* Editorial Header */}
      <section className="catalog-hero">
        <div className="container">
          <div className="catalog-hero__inner">
            <div>
              <p className="section-eyebrow">{config.eyebrow}</p>
              <h1 className="catalog-hero__title">
                {config.title} <em>{config.accent}</em>
              </h1>
              <p className="catalog-hero__subtitle">{config.subtitle}</p>
            </div>
            <div className="catalog-hero__stats">
              <div className="catalog-stat">
                <span>Showing</span>
                <strong>{filteredProducts.length} Pieces</strong>
              </div>
              <div className="catalog-stat">
                <span>Fit Engine</span>
                <strong>
                  <Sparkles size={14} /> AI Calibrated
                </strong>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 10-Capsule Selector on Collections Route */}
      {mode === 'collections' && (
        <section className="capsule-strip">
          <div className="container">
            <div className="capsule-strip__row">
              <button
                type="button"
                className={`capsule-pill ${
                  selectedCapsule === 'all' ? 'capsule-pill--active' : ''
                }`}
                onClick={() => handleCapsuleClick('all')}
              >
                <span>00</span> All 10 Capsules
              </button>
              {EXCLUSIVE_COLLECTIONS.map((col) => (
                <button
                  key={col.id}
                  type="button"
                  className={`capsule-pill ${
                    selectedCapsule === col.id ? 'capsule-pill--active' : ''
                  }`}
                  onClick={() => handleCapsuleClick(col.id)}
                >
                  <span>{col.number}</span> {col.title}
                </button>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Filter Toolbar & Product Grid */}
      <section className="section section--compact">
        <div className="container">
          <div className="catalog-toolbar">
            <div className="catalog-toolbar__group">
              <span className="catalog-toolbar__label">
                <SlidersHorizontal size={14} /> Category
              </span>
              <div className="catalog-chips">
                {categories.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    className={`trending-filter ${
                      selectedCategory === cat ? 'trending-filter--active' : ''
                    }`}
                    onClick={() => setCategoryOverride({ mode, value: cat })}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            <div className="catalog-toolbar__controls">
              <div className="catalog-select-wrap">
                <label htmlFor="size-filter">Size</label>
                <select
                  id="size-filter"
                  value={selectedSize}
                  onChange={(e) => setSelectedSize(e.target.value)}
                >
                  {sizes.map((s) => (
                    <option key={s} value={s}>
                      {s === 'All' ? 'All Sizes' : s}
                    </option>
                  ))}
                </select>
              </div>

              <div className="catalog-select-wrap">
                <label htmlFor="sort-select">Sort</label>
                <select
                  id="sort-select"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value)}
                >
                  <option value="featured">Atelier Featured</option>
                  <option value="price-asc">Price: Low to High</option>
                  <option value="price-desc">Price: High to Low</option>
                </select>
              </div>

              {(selectedCategory !== 'All' ||
                selectedCapsule !== 'all' ||
                selectedSize !== 'All') && (
                <button
                  type="button"
                  className="catalog-reset-btn"
                  onClick={resetFilters}
                >
                  <RotateCcw size={13} />
                  <span>Reset</span>
                </button>
              )}
            </div>
          </div>

          {filteredProducts.length > 0 ? (
            <div className="products-grid">
              {filteredProducts.map((product) => (
                <ProductCard
                  key={product.id}
                  product={product}
                  onPreviewTryOn={handlePreviewTryOn}
                />
              ))}
            </div>
          ) : (
            <div className="catalog-empty">
              <h3>No Atelier Pieces Match Current Filters</h3>
              <p>
                Reset your capsule or size filters to explore the full curated
                runway edit.
              </p>
              <button
                type="button"
                className="btn btn--outline"
                onClick={resetFilters}
              >
                Show All Pieces
              </button>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
