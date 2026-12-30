import { Link } from 'react-router-dom';
import { ArrowLeft, UserPlus } from 'lucide-react';
import './BodyMeasurements.css';

export default function BodyMeasurements() {
  return (
    <div className="bm-page">
      <div className="container">
        <div className="bm-head">
          <Link to="/virtual-try-on" className="pdp-back-btn">
            <ArrowLeft size={15} />
            <span>Back to Virtual Try-On</span>
          </Link>
          <p className="section-eyebrow">Tailored Calibration</p>
          <h1 className="catalog-hero__title">
            Personal <em>Body Measurements</em>
          </h1>
        </div>

        <div className="catalog-empty">
          <h3>Body Photo Capture</h3>
          <p>
            Capture your Front full-body photograph. This real photo may later
            be used for body measurement estimation, size recommendations, and virtual try-on.
          </p>
          <Link to="/create-avatar" className="btn btn--gold">
            <UserPlus size={15} />
            <span>CAPTURE MY BODY PHOTOS</span>
          </Link>
        </div>
      </div>
    </div>
  );
}
