import React, { useEffect } from 'react';

const TYPE_META = {
  success: { bg: 'rgba(16, 185, 129, 0.16)', border: '#10b981', color: '#a7f3d0', label: 'Success' },
  error: { bg: 'rgba(244, 63, 94, 0.18)', border: '#f43f5e', color: '#fecdd3', label: 'Error' },
  warning: { bg: 'rgba(245, 158, 11, 0.18)', border: '#f59e0b', color: '#fde68a', label: 'Warning' },
  info: { bg: 'rgba(99, 102, 241, 0.18)', border: '#6366f1', color: '#c7d2fe', label: 'Info' },
};

function ToastItem({ toast, onDismiss }) {
  const meta = TYPE_META[toast.type] || TYPE_META.info;

  useEffect(() => {
    const ms = toast.durationMs || (toast.onUndo ? 7000 : 4500);
    const t = setTimeout(() => onDismiss(toast.id), ms);
    return () => clearTimeout(t);
  }, [toast.id, toast.durationMs, toast.onUndo, onDismiss]);

  return (
    <div
      role="status"
      className="toast-item"
      style={{
        background: meta.bg,
        borderColor: meta.border,
        color: meta.color,
      }}
    >
      <div className="toast-body">
        <strong className="toast-title">{toast.title || meta.label}</strong>
        <span className="toast-msg">{toast.message}</span>
      </div>
      <div className="toast-actions">
        {toast.onUndo && (
          <button
            type="button"
            className="toast-undo-btn"
            onClick={() => {
              toast.onUndo();
              onDismiss(toast.id);
            }}
          >
            Undo
          </button>
        )}
        <button
          type="button"
          className="toast-close-btn"
          aria-label="Close notification"
          onClick={() => onDismiss(toast.id)}
        >
          ×
        </button>
      </div>
    </div>
  );
}

export default function ToastContainer({ toasts, onDismiss }) {
  if (!toasts || toasts.length === 0) return null;
  return (
    <div className="toast-stack" aria-live="polite">
      {toasts.map((t) => (
        <ToastItem key={t.id} toast={t} onDismiss={onDismiss} />
      ))}
    </div>
  );
}
