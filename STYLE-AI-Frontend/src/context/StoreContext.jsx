import { useState, useCallback, useMemo } from 'react';
import { EXTENDED_PRODUCTS } from '../data/catalogData';
import { StoreContext } from './useStore';

export function StoreProvider({ children }) {
  const [wishlistIds, setWishlistIds] = useState([
    'aurelia-trench',
    'elysian-gown',
    'savile-cashmere-suit',
  ]);

  const [cartItems, setCartItems] = useState([
    {
      ...EXTENDED_PRODUCTS[0],
      size: 'S',
      qty: 1,
    },
  ]);

  const [fitProfile, setFitProfile] = useState({
    size: 'S',
    heightCm: 174,
    weightKg: 64,
    fitPref: 'tailored',
  });

  const [selectedTryOnProduct, setSelectedTryOnProduct] = useState(
    EXTENDED_PRODUCTS[0]
  );

  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const [isCartOpen, setIsCartOpen] = useState(false);
  const [isWishlistOpen, setIsWishlistOpen] = useState(false);
  const [isAccountOpen, setIsAccountOpen] = useState(false);
  const [toastMsg, setToastMsg] = useState('');

  const showToast = useCallback((msg) => {
    setToastMsg(msg);
    setTimeout(() => {
      setToastMsg((current) => (current === msg ? '' : current));
    }, 3200);
  }, []);

  const toggleWishlist = useCallback(
    (productId) => {
      setWishlistIds((prev) => {
        const exists = prev.includes(productId);
        const next = exists
          ? prev.filter((id) => id !== productId)
          : [...prev, productId];
        showToast(
          exists ? 'Removed from your wishlist.' : 'Saved to your wishlist.'
        );
        return next;
      });
    },
    [showToast]
  );

  const addToCart = useCallback(
    (product, size) => {
      const chosenSize = size || product.sizes[0];
      setCartItems((prev) => {
        const existing = prev.find(
          (item) => item.id === product.id && item.size === chosenSize
        );
        if (existing) {
          return prev.map((item) =>
            item.id === product.id && item.size === chosenSize
              ? { ...item, qty: item.qty + 1 }
              : item
          );
        }
        return [...prev, { ...product, size: chosenSize, qty: 1 }];
      });
      showToast(`Added ${product.name} (${chosenSize}) to your bag.`);
    },
    [showToast]
  );

  const updateCartQty = useCallback((id, size, delta) => {
    setCartItems((prev) =>
      prev
        .map((item) =>
          item.id === id && item.size === size
            ? { ...item, qty: item.qty + delta }
            : item
        )
        .filter((item) => item.qty > 0)
    );
  }, []);

  const removeCartItem = useCallback((id, size) => {
    setCartItems((prev) =>
      prev.filter((item) => !(item.id === id && item.size === size))
    );
  }, []);

  const clearCart = useCallback(() => {
    setCartItems([]);
  }, []);

  const updateFitProfile = useCallback(
    (updates) => {
      setFitProfile((prev) => ({ ...prev, ...updates }));
      if (updates.size) {
        showToast(`AI Fit Profile locked to Size ${updates.size}.`);
      }
    },
    [showToast]
  );

  const wishlistProducts = useMemo(
    () => EXTENDED_PRODUCTS.filter((p) => wishlistIds.includes(p.id)),
    [wishlistIds]
  );

  const cartCount = useMemo(
    () => cartItems.reduce((sum, item) => sum + item.qty, 0),
    [cartItems]
  );

  const cartSubtotal = useMemo(
    () => cartItems.reduce((sum, item) => sum + item.price * item.qty, 0),
    [cartItems]
  );

  const value = {
    products: EXTENDED_PRODUCTS,
    wishlistIds,
    wishlistProducts,
    cartItems,
    cartCount,
    cartSubtotal,
    fitProfile,
    selectedTryOnProduct,
    setSelectedTryOnProduct,
    isSearchOpen,
    setIsSearchOpen,
    isCartOpen,
    setIsCartOpen,
    isWishlistOpen,
    setIsWishlistOpen,
    isAccountOpen,
    setIsAccountOpen,
    toastMsg,
    showToast,
    toggleWishlist,
    addToCart,
    updateCartQty,
    removeCartItem,
    clearCart,
    updateFitProfile,
  };

  return (
    <StoreContext.Provider value={value}>{children}</StoreContext.Provider>
  );
}
