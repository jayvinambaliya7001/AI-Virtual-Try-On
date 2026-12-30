import hashlib
import hmac
import json
import logging
import time
import uuid
from typing import Any, Dict, Optional

import httpx

from app.config import NODE_BACKEND_URL, WEBHOOK_SECRET

logger = logging.getLogger("tryon.webhook")


def sign_payload(raw_body: bytes, secret: str = WEBHOOK_SECRET) -> str:
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class WebhookService:
    """Sends HMAC-signed stage progress, completion, and failure webhooks to Node.js."""

    def __init__(
        self,
        base_url: str = NODE_BACKEND_URL,
        secret: str = WEBHOOK_SECRET,
        max_retries: int = 3,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.secret = secret
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            self._client = httpx.Client(
                timeout=self.timeout_seconds,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        return self._client

    def _post_signed(self, endpoint: str, payload: Dict[str, Any]) -> bool:
        url = f"{self.base_url}{endpoint}"
        raw_body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        signature = sign_payload(raw_body, self.secret)
        event_id = payload.get("eventId") or str(uuid.uuid4())
        headers = {
            "Content-Type": "application/json",
            "X-Webhook-Signature": signature,
            "X-Event-Id": str(event_id),
            "X-Job-Id": str(payload.get("jobId", "")),
        }

        for attempt in range(1, self.max_retries + 1):
            try:
                client = self._get_client()
                resp = client.post(url, content=raw_body, headers=headers)
                if 200 <= resp.status_code < 300:
                    return True
                logger.warning(
                    "Webhook %s returned HTTP %s (attempt %d/%d): %s",
                    url,
                    resp.status_code,
                    attempt,
                    self.max_retries,
                    resp.text[:300],
                )
            except Exception as exc:
                logger.warning(
                    "Webhook delivery error to %s (attempt %d/%d): %s",
                    url,
                    attempt,
                    self.max_retries,
                    exc,
                )
            if attempt < self.max_retries:
                time.sleep(0.5 * (2 ** (attempt - 1)))

        logger.error("Webhook delivery failed permanently for %s payload=%s", url, payload)
        return False

    def send_stage_update(
        self,
        job_id: str,
        model: str,
        status: str,
        output_path: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        duration: Optional[float] = None,
        error_message: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> bool:
        payload: Dict[str, Any] = {
            "eventId": f"{job_id}:{model}:{status}:{uuid.uuid4().hex[:8]}",
            "jobId": job_id,
            "model": model,
            "status": status,
            "outputPath": output_path,
            "startedAt": started_at,
            "completedAt": completed_at,
            "duration": duration,
            "errorMessage": error_message,
        }
        if extra:
            payload["extra"] = extra
        return self._post_signed("/api/webhooks/tryon-progress", payload)

    def send_job_completed(self, job_id: str, result_path: str, completed_at: str) -> bool:
        payload = {
            "eventId": f"{job_id}:job:completed",
            "jobId": job_id,
            "status": "completed",
            "resultPath": result_path,
            "completedAt": completed_at,
        }
        return self._post_signed("/api/webhooks/tryon-completed", payload)

    def send_job_failed(
        self,
        job_id: str,
        failed_model: str,
        error_message: str,
        completed_at: str,
    ) -> bool:
        payload = {
            "eventId": f"{job_id}:job:failed:{failed_model}",
            "jobId": job_id,
            "status": "failed",
            "model": failed_model,
            "errorMessage": error_message,
            "completedAt": completed_at,
        }
        return self._post_signed("/api/webhooks/tryon-failed", payload)
