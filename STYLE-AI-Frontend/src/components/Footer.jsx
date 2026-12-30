import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Sparkles, ArrowRight, CheckCircle2, ShieldCheck, Globe, Award } from 'lucide-react';
import './Footer.css';

const CURRENT_YEAR = new Date().getFullYear();

export default function Footer() {
  const [email, setEmail] = useState('');
  const [subscribed, setSubscribed] = useState(false);

  const handleSubscribe = (e) => {
    e.preventDefault();
    if (!email.trim() || !email.includes('@')) return;
    setSubscribed(true);
    setEmail('');
  };

  return (
    <footer className="footer">
      <div className="container">
        {/* Luxury Assurance Bar */}
        <div className="footer__assurances">
          <div className="footer__assurance">
            <ShieldCheck size={18} />
            <div>
              <strong>AI Fit Guarantee</strong>
              <span>Complimentary atelier alterations on every order</span>
            </div>
          </div>
          <div className="footer__assurance">
            <Globe size={18} />
            <div>
              <strong>48-Hour Global Courier</strong>
              <span>Insured white-glove delivery from Paris & Milan</span>
            </div>
          </div>
          <div className="footer__assurance">
            <Award size={18} />
            <div>
              <strong>Certified Craftsmanship</strong>
              <span>Numbered editions in Mulberry silk & Tuscan leather</span>
            </div>
          </div>
        </div>

        {/* Multi-column Main Grid */}
        <div className="footer__grid">
          <div className="footer__brand-col">
            <Link to="/" className="footer__logo">
              <Sparkles size={15} />
              <span>
                STYLE <em>AI</em>
              </span>
            </Link>
            <p className="footer__tagline">
              Where haute architectural tailoring meets neural garment
              intelligence. Crafted in limited runs for discerning global
              wardrobes.
            </p>
            <p className="footer__address">
              24 Rue du Faubourg Saint-Honoré · Paris · Milan · New York
            </p>
          </div>

          <div className="footer__col">
            <h4>Maison</h4>
            <ul>
              <li><Link to="/women">Women’s Couture</Link></li>
              <li><Link to="/men">Menswear Tailoring</Link></li>
              <li><Link to="/collections">Exclusive Collections</Link></li>
              <li><Link to="/new-arrivals">New Arrivals</Link></li>
            </ul>
          </div>

          <div className="footer__col">
            <h4>AI Atelier</h4>
            <ul>
              <li><Link to="/virtual-try-on">Virtual Try-On Studio</Link></li>
              <li><Link to="/#size-finder">Smart Size Finder</Link></li>
              <li><Link to="/#ai-assistant">AI Fashion Assistant</Link></li>
              <li><Link to="/#how-it-works">How It Works</Link></li>
            </ul>
          </div>

          <div className="footer__col">
            <h4>Client Care</h4>
            <ul>
              <li><Link to="/account">Private Client Account</Link></li>
              <li><Link to="/checkout">Atelier Bag & Checkout</Link></li>
              <li><Link to="/#reviews">Client Reviews</Link></li>
              <li><Link to="/product/aurelia-trench">Featured Runway Piece</Link></li>
            </ul>
          </div>

          <div className="footer__newsletter">
            <h4>Private Dispatch</h4>
            <p>
              Receive early access to numbered capsule drops, runway previews,
              and private AI fitting invitations.
            </p>

            {subscribed ? (
              <div className="footer__subscribed">
                <CheckCircle2 size={16} />
                <span>Welcome to the STYLE AI Private List.</span>
              </div>
            ) : (
              <form className="footer__form" onSubmit={handleSubscribe}>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Enter your email address"
                  aria-label="Newsletter email address"
                />
                <button type="submit" aria-label="Subscribe to newsletter">
                  <ArrowRight size={16} />
                </button>
              </form>
            )}
          </div>
        </div>

        <div className="footer__bottom">
          <p>© {CURRENT_YEAR} STYLE AI Atelier. All rights reserved.</p>
          <div className="footer__legal">
            <Link to="/collections">Privacy Policy</Link>
            <Link to="/virtual-try-on">Terms of Craft</Link>
            <Link to="/account">Atelier Concierge</Link>
          </div>
        </div>
      </div>
    </footer>
  );
}
