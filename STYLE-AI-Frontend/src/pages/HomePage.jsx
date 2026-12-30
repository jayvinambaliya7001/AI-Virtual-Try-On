import { useNavigate } from 'react-router-dom';
import HeroSection from '../components/HeroSection';
import CategorySection from '../components/CategorySection';
import CollectionsSection from '../components/CollectionsSection';
import TrendingProducts from '../components/TrendingProducts';
import VirtualTryOnBanner from '../components/VirtualTryOnBanner';
import SmartSizeFinder from '../components/SmartSizeFinder';
import HowItWorks from '../components/HowItWorks';
import AiFashionAssistant from '../components/AiFashionAssistant';
import CustomerReviews from '../components/CustomerReviews';
import { useStore } from '../context/useStore';
import './HomePage.css';

export default function HomePage() {
  const navigate = useNavigate();
  const {
    selectedTryOnProduct,
    setSelectedTryOnProduct,
    addToCart,
    updateFitProfile,
    showToast,
  } = useStore();

  const handlePreviewTryOn = (product) => {
    setSelectedTryOnProduct(product);
    navigate('/virtual-try-on');
    showToast(`Loaded ${product.name} into Virtual Try-On Studio.`);
  };

  const handleSelectCategory = (categoryId) => {
    if (categoryId === 'men') {
      navigate('/men');
    } else if (categoryId === 'women') {
      navigate('/women');
    } else {
      navigate(`/collections?category=${encodeURIComponent(categoryId)}`);
    }
  };

  const handleExploreCollection = (collection) => {
    navigate(`/collections?capsule=${encodeURIComponent(collection.id)}`);
  };

  return (
    <>
      <HeroSection />
      <CategorySection onSelectCategory={handleSelectCategory} />
      <CollectionsSection onExploreCollection={handleExploreCollection} />
      <TrendingProducts onPreviewTryOn={handlePreviewTryOn} />
      <VirtualTryOnBanner
        selectedProduct={selectedTryOnProduct}
        onExploreClick={() => navigate('/virtual-try-on')}
      />
      <SmartSizeFinder
        onApplySize={(size) => updateFitProfile({ size })}
      />
      <HowItWorks />
      <AiFashionAssistant onAddToCart={addToCart} />
      <CustomerReviews />
    </>
  );
}
