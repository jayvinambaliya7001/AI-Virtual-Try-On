import { createContext, useContext } from 'react';

export const AvatarContext = createContext(null);

export function useAvatar() {
  const ctx = useContext(AvatarContext);
  if (!ctx) {
    throw new Error('useAvatar must be used inside AvatarProvider');
  }
  return ctx;
}
