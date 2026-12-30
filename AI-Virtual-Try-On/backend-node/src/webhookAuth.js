const crypto = require('crypto');

function getWebhookSecret() {
  const secret = (process.env.WEBHOOK_SECRET || '').trim();
  if (!secret || secret.length < 32) {
    return null;
  }
  return secret;
}

function verifyWebhookSignature(req, res, next) {
  const secret = getWebhookSecret();
  if (!secret) {
    return res.status(500).json({ error: 'Server webhook authentication is not configured.' });
  }

  const signature = req.get('X-Webhook-Signature') || '';
  const rawBody = req.rawBody;

  if (!rawBody) {
    return res.status(400).json({ error: 'Missing raw request body for signature verification' });
  }

  const expected =
    'sha256=' +
    crypto.createHmac('sha256', secret).update(rawBody).digest('hex');

  const sigBuf = Buffer.from(signature, 'utf8');
  const expBuf = Buffer.from(expected, 'utf8');

  if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
    return res.status(401).json({ error: 'Invalid webhook signature' });
  }

  return next();
}

module.exports = { verifyWebhookSignature, getWebhookSecret };
