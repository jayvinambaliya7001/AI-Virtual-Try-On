import { useState } from 'react';
import { TRENDING_PRODUCTS } from '../data/homeData';
import ProductCard from './ProductCard';
import './TrendingProducts.css';

export default function TrendingProducts({ onPreviewTryOn }) {
  const [activeFilter, setActiveFilter] = useState('All');

  const filters = ['All', 'Outerwear', 'Menswear', "Women's Couture", 'Leather Goods', 'Footwear'];

  const visibleProducts =
    activeFilter === 'All'
      ? TRENDING_PRODUCTS
      : TRENDING_PRODUCTS.filter((p) => p.category === activeFilter);

  return (
    <section id="trending" className="section">
      <div className="container">
        <div className="section-header">
          <div>
            <p className="section-eyebrow">Most Coveted</p>
            <h2 className="section-title">
              Trending <em>Pieces</em>
            </h2>
          </div>

          <div className="trending-filters" role="tablist" aria-label="Filter trending products">
            {filters.map((f) => (
              <button
                key={f}
                type="button"
                role="tab"
                aria-selected={activeFilter === f}
                className={`trending-filter ${
                  activeFilter === f ? 'trending-filter--active' : ''
                }`}
                onClick={() => setActiveFilter(f)}
              >
                {f}
              </button>
            ))}
          </div>
        </div>

        <div className="products-grid">
          {visibleProducts.map((product) => (
            <ProductCard
              key={product.id}
              product={product}
              onPreviewTryOn={onPreviewTryOn}
            />
          ))}
        </div>
      </div>
    </section>
  );
}
