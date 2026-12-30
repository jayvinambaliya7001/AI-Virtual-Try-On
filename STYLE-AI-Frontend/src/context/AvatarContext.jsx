import { useState, useCallback, useEffect } from 'react';
import { AvatarContext } from './useAvatar';
import { TRYON_GARMENTS } from '../data/garmentCatalog';
import {
  checkAvatarBackendHealth,
  deletePersonalAvatar as apiDeletePersonalAvatar,
  deleteUploadedPhotos as apiDeleteUploadedPhotos,
} from '../services/avatarService';

const STORAGE_KEY_AVATAR = 'styleai_personal_avatar_v1';
const STORAGE_KEY_OUTFITS = 'styleai_saved_outfits_v1';
const STORAGE_KEY_AUTH = 'styleai_client_auth_v1';

export function AvatarProvider({ children }) {
  // Uploaded wizard photos (kept in memory during session; preview URLs revoked on delete)
  const [photos, setPhotos] = useState({
    front: null,
  });

  const [consent, setConsent] = useState(false);
  const [userHeightHint, setUserHeightHint] = useState(173);

  // Persisted generated personal avatar (if saved) or session avatar
  const [personalAvatar, setPersonalAvatar] = useState(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_AVATAR);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });

  const [avatarMode, setAvatarMode] = useState(() => (personalAvatar ? 'personal' : 'demo'));

  // Preserved outfit state shared seamlessly between Demo Avatar and Personal Avatar
  const [selectedGarment, setSelectedGarment] = useState(TRYON_GARMENTS[3]); // Aurelia Jacket default
  const [selectedColor, setSelectedColor] = useState(TRYON_GARMENTS[3].colors[0]);
  const [selectedSize, setSelectedSize] = useState('S');

  const [backendStatus, setBackendStatus] = useState({
    checked: false,
    reachable: false,
    externalProviderConfigured: false,
    mode: 'unknown',
  });

  const [savedOutfits, setSavedOutfits] = useState(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_OUTFITS);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });

  // Guest-first auth state (login only prompted when saving avatar / measurements / outfits)
  const [userAccount, setUserAccount] = useState(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_AUTH);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });
  const [authPrompt, setAuthPrompt] = useState({
    open: false,
    reason: '',
    onSuccess: null,
  });

  const refreshBackendStatus = useCallback(async () => {
    try {
      const info = await checkAvatarBackendHealth();
      setBackendStatus({
        checked: true,
        reachable: true,
        externalProviderConfigured: Boolean(info.externalProviderConfigured),
        mode: info.mode,
      });
    } catch {
      setBackendStatus({
        checked: true,
        reachable: false,
        externalProviderConfigured: false,
        mode: 'offline',
      });
    }
  }, []);

  useEffect(() => {
    let active = true;
    checkAvatarBackendHealth()
      .then((info) => {
        if (!active) return;
        setBackendStatus({
          checked: true,
          reachable: true,
          externalProviderConfigured: Boolean(info.externalProviderConfigured),
          mode: info.mode,
        });
      })
      .catch(() => {
        if (!active) return;
        setBackendStatus({
          checked: true,
          reachable: false,
          externalProviderConfigured: false,
          mode: 'offline',
        });
      });
    return () => {
      active = false;
    };
  }, []);

  const setPhotoSlot = useCallback((slot, photoObj) => {
    setPhotos((prev) => {
      if (prev[slot]?.previewUrl) {
        URL.revokeObjectURL(prev[slot].previewUrl);
      }
      return { ...prev, [slot]: photoObj };
    });
  }, []);

  const removePhotoSlot = useCallback((slot) => {
    setPhotos((prev) => {
      if (prev[slot]?.previewUrl) {
        URL.revokeObjectURL(prev[slot].previewUrl);
      }
      return { ...prev, [slot]: null };
    });
  }, []);

  const clearAllPhotos = useCallback(async () => {
    setPhotos((prev) => {
      Object.values(prev).forEach((p) => {
        if (p?.previewUrl) URL.revokeObjectURL(p.previewUrl);
      });
      return { front: null };
    });
    if (personalAvatar?.avatarId) {
      try {
        await apiDeleteUploadedPhotos(personalAvatar.avatarId);
      } catch {
        // Non-blocking cleanup
      }
      setPersonalAvatar((prev) => (prev ? { ...prev, savedPhotos: [] } : null));
    }
  }, [personalAvatar]);

  const selectOutfitGarment = useCallback((garment, preserveSize = true) => {
    setSelectedGarment(garment);
    setSelectedColor(garment.colors[0]);
    if (!preserveSize || !garment.sizes.includes(selectedSize)) {
      setSelectedSize(garment.sizes.includes('S') ? 'S' : garment.sizes[0]);
    }
  }, [selectedSize]);

  const requireAuthForAction = useCallback(
    (reason, actionFn) => {
      if (userAccount) {
        actionFn();
        return true;
      }
      setAuthPrompt({
        open: true,
        reason,
        onSuccess: actionFn,
      });
      return false;
    },
    [userAccount]
  );

  const signInOrRegister = useCallback(
    (profile) => {
      const account = {
        name: profile.name || 'Atelier Client',
        email: profile.email,
        signedInAt: new Date().toISOString(),
      };
      setUserAccount(account);
      localStorage.setItem(STORAGE_KEY_AUTH, JSON.stringify(account));
      const pending = authPrompt.onSuccess;
      setAuthPrompt({ open: false, reason: '', onSuccess: null });
      if (typeof pending === 'function') {
        pending(account);
      }
    },
    [authPrompt]
  );

  const signOut = useCallback(() => {
    setUserAccount(null);
    localStorage.removeItem(STORAGE_KEY_AUTH);
  }, []);

  const persistPersonalAvatar = useCallback((avatarData) => {
    setPersonalAvatar(avatarData);
    setAvatarMode('personal');
    if (avatarData?.measurements?.recommendedSize) {
      setSelectedSize(avatarData.measurements.recommendedSize);
    }
    try {
      localStorage.setItem(STORAGE_KEY_AVATAR, JSON.stringify(avatarData));
    } catch {
      // Storage quota ignored
    }
  }, []);

  const saveAvatarToAccount = useCallback(
    (avatarOverride, onDone) => {
      const target = avatarOverride || personalAvatar;
      if (!target) return;
      requireAuthForAction(
        'Sign in or create a free STYLE AI account to save your personal 3D avatar and body measurements.',
        () => {
          const savedRecord = { ...target, savedToAccount: true, savedAt: new Date().toISOString() };
          persistPersonalAvatar(savedRecord);
          if (typeof onDone === 'function') onDone();
        }
      );
    },
    [personalAvatar, persistPersonalAvatar, requireAuthForAction]
  );

  const saveCurrentOutfit = useCallback(
    (onDone) => {
      requireAuthForAction(
        'Sign in or create an account to save this outfit to your STYLE AI Lookbook.',
        () => {
          const entry = {
            id: `look_${Date.now()}`,
            garment: selectedGarment,
            color: selectedColor,
            size: selectedSize,
            avatarType: avatarMode,
            savedAt: new Date().toISOString(),
          };
          setSavedOutfits((prev) => {
            const next = [entry, ...prev];
            localStorage.setItem(STORAGE_KEY_OUTFITS, JSON.stringify(next));
            return next;
          });
          if (typeof onDone === 'function') onDone(entry);
        }
      );
    },
    [avatarMode, requireAuthForAction, selectedColor, selectedGarment, selectedSize]
  );

  const removePersonalAvatar = useCallback(async () => {
    if (personalAvatar?.avatarId) {
      try {
        await apiDeletePersonalAvatar(personalAvatar.avatarId);
      } catch {
        // Ignore if server was restarted
      }
    }
    setPersonalAvatar(null);
    setAvatarMode('demo');
    localStorage.removeItem(STORAGE_KEY_AVATAR);
  }, [personalAvatar]);

  const value = {
    photos,
    setPhotoSlot,
    removePhotoSlot,
    clearAllPhotos,
    consent,
    setConsent,
    userHeightHint,
    setUserHeightHint,
    personalAvatar,
    setPersonalAvatar: persistPersonalAvatar,
    avatarMode,
    setAvatarMode,
    selectedGarment,
    selectedColor,
    setSelectedColor,
    selectedSize,
    setSelectedSize,
    selectOutfitGarment,
    backendStatus,
    refreshBackendStatus,
    savedOutfits,
    saveCurrentOutfit,
    saveAvatarToAccount,
    removePersonalAvatar,
    userAccount,
    authPrompt,
    closeAuthPrompt: () => setAuthPrompt({ open: false, reason: '', onSuccess: null }),
    requireAuthForAction,
    signInOrRegister,
    signOut,
  };

  return <AvatarContext.Provider value={value}>{children}</AvatarContext.Provider>;
}
