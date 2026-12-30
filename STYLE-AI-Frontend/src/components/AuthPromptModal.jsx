import { useState } from 'react';
import { X, Lock, Sparkles } from 'lucide-react';
import { useAvatar } from '../context/useAvatar';
import './AuthPromptModal.css';

export default function AuthPromptModal() {
  const { authPrompt, closeAuthPrompt, signInOrRegister } = useAvatar();
  const [mode, setMode] = useState('signup');
  const [name, setName] = useState('Claire Beaumont');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');

  if (!authPrompt.open) return null;

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!email.trim()) return;
    signInOrRegister({
      name: mode === 'signup' ? name.trim() : email.split('@')[0],
      email: email.trim(),
    });
  };

  return (
    <div className="luxury-modal-backdrop" onClick={closeAuthPrompt}>
      <div
        className="auth-modal"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Save to STYLE AI Account"
      >
        <div className="auth-modal__head">
          <div className="auth-modal__brand">
            <Sparkles size={16} />
            <span>STYLE AI PRIVATE ACCOUNT</span>
          </div>
          <button type="button" onClick={closeAuthPrompt} aria-label="Close sign in dialog">
            <X size={18} />
          </button>
        </div>

        <p className="auth-modal__reason">{authPrompt.reason}</p>

        <div className="auth-modal__tabs">
          <button
            type="button"
            className={mode === 'signup' ? 'active' : ''}
            onClick={() => setMode('signup')}
          >
            Create Account
          </button>
          <button
            type="button"
            className={mode === 'login' ? 'active' : ''}
            onClick={() => setMode('login')}
          >
            Sign In
          </button>
        </div>

        <form className="auth-modal__form" onSubmit={handleSubmit}>
          {mode === 'signup' && (
            <label>
              <span>Full Name</span>
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Your name"
              />
            </label>
          )}
          <label>
            <span>Email Address</span>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="client@example.com"
            />
          </label>
          <label>
            <span>Password</span>
            <input
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 6 characters"
            />
          </label>

          <button type="submit" className="btn btn--gold auth-modal__submit">
            <Lock size={14} />
            <span>{mode === 'signup' ? 'Create Account & Save' : 'Sign In & Save'}</span>
          </button>
        </form>
      </div>
    </div>
  );
}
