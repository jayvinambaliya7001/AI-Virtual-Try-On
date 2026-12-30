import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { StoreProvider } from './context/StoreContext';
import { AvatarProvider } from './context/AvatarContext';
import Layout from './components/Layout';
import HomePage from './pages/HomePage';
import CatalogPage from './pages/CatalogPage';
import VirtualTryOn from './pages/VirtualTryOn';
import LiveTryOnPage from './pages/LiveTryOnPage';
import CreateAvatar from './pages/CreateAvatar';
import BodyMeasurements from './pages/BodyMeasurements';
import ProductDetailPage from './pages/ProductDetailPage';
import AccountPage from './pages/AccountPage';
import CheckoutPage from './pages/CheckoutPage';

export default function App() {
  return (
    <BrowserRouter>
      <StoreProvider>
        <AvatarProvider>
          <Layout>
            <Routes>
              <Route path="/" element={<HomePage />} />
              <Route path="/men" element={<CatalogPage mode="men" />} />
              <Route path="/women" element={<CatalogPage mode="women" />} />
              <Route
                path="/new-arrivals"
                element={<CatalogPage mode="new-arrivals" />}
              />
              <Route
                path="/collections"
                element={<CatalogPage mode="collections" />}
              />
              <Route path="/virtual-try-on" element={<VirtualTryOn />} />
              <Route path="/virtual-try-on/live" element={<LiveTryOnPage />} />
              <Route path="/create-avatar" element={<CreateAvatar />} />
              <Route path="/body-measurements" element={<BodyMeasurements />} />
              <Route path="/product/:id" element={<ProductDetailPage />} />
              <Route path="/account" element={<AccountPage />} />
              <Route path="/checkout" element={<CheckoutPage />} />
              <Route path="*" element={<HomePage />} />
            </Routes>
          </Layout>
        </AvatarProvider>
      </StoreProvider>
    </BrowserRouter>
  );
}
