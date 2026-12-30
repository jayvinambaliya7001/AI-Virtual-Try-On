import { useEffect } from 'react';
import { useLocation } from 'react-router-dom';
import Navbar, { SearchOverlay } from './Navbar';
import Footer from './Footer';
import { CartDrawer, WishlistDrawer, AccountModal } from './LuxuryDrawers';
import AuthPromptModal from './AuthPromptModal';
import { useStore } from '../context/useStore';

export default function Layout({ children }) {
  const { pathname, hash } = useLocation();
  const {
    products,
    wishlistIds,
    wishlistProducts,
    cartItems,
    cartCount,
    fitProfile,
    isSearchOpen,
    setIsSearchOpen,
    isCartOpen,
    setIsCartOpen,
    isWishlistOpen,
    setIsWishlistOpen,
    isAccountOpen,
    setIsAccountOpen,
    toastMsg,
    toggleWishlist,
    addToCart,
    updateCartQty,
    removeCartItem,
  } = useStore();

  useEffect(() => {
    if (hash) {
      const target = document.querySelector(hash);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        return;
      }
    }
    window.scrollTo({ top: 0, behavior: 'instant' });
  }, [pathname, hash]);

  return (
    <div className="home-page">
      <Navbar
        wishlistCount={wishlistIds.length}
        cartCount={cartCount}
        onOpenSearch={() => setIsSearchOpen(true)}
        onOpenWishlist={() => setIsWishlistOpen(true)}
        onOpenCart={() => setIsCartOpen(true)}
        onOpenAccount={() => setIsAccountOpen(true)}
      />

      <main>{children}</main>

      <Footer />

      <SearchOverlay
        isOpen={isSearchOpen}
        onClose={() => setIsSearchOpen(false)}
        products={products}
      />

      <CartDrawer
        isOpen={isCartOpen}
        onClose={() => setIsCartOpen(false)}
        items={cartItems}
        onUpdateQty={updateCartQty}
        onRemoveItem={removeCartItem}
      />

      <WishlistDrawer
        isOpen={isWishlistOpen}
        onClose={() => setIsWishlistOpen(false)}
        items={wishlistProducts}
        onMoveToCart={(item) => {
          addToCart(item, item.sizes[0]);
          toggleWishlist(item.id);
        }}
        onRemove={toggleWishlist}
      />

      <AccountModal
        isOpen={isAccountOpen}
        onClose={() => setIsAccountOpen(false)}
        savedSize={fitProfile.size}
      />

      <AuthPromptModal />

      {toastMsg && (
        <div className="luxury-toast" role="status" aria-live="polite">
          <span className="luxury-toast__dot" />
          <span>{toastMsg}</span>
        </div>
      )}
    </div>
  );
}
