import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import AvatarCreationWizard from '../components/AvatarCreationWizard';
import './CreateAvatar.css';

export default function CreateAvatar() {
  return (
    <div className="create-avatar-page">
      <div className="container">
        <div className="create-avatar-head">
          <Link to="/virtual-try-on" className="pdp-back-btn">
            <ArrowLeft size={15} />
            <span>Back to Virtual Try-On</span>
          </Link>

          <p className="section-eyebrow">Body Photo Capture</p>
          <h1 className="catalog-hero__title">
            Capture Your <em>Body Photos</em>
          </h1>
          <p className="catalog-hero__subtitle">
            Capture one real front photograph.
            Your confirmed photos are stored privately for future body measurement
            and size recommendations.
          </p>
        </div>

        <AvatarCreationWizard />
      </div>
    </div>
  );
}
