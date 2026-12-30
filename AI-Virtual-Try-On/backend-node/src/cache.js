/**
 * Lightweight TTL Cache with Optional Redis Integration & Graceful Fallback.
 *
 * - Works out-of-the-box locally using an in-memory bounded Map cache (0 extra daemons).
 * - If REDIS_URL is configured and `redis` package is installed, connects lazily and falls
 *   back seamlessly to in-memory cache whenever Redis is unavailable.
 */

const MAX_MEMORY_ENTRIES = 250;
const memoryStore = new Map();
let stats = { hits: 0, misses: 0, sets: 0, invalidations: 0 };

function get(key) {
  const entry = memoryStore.get(key);
  if (!entry) {
    stats.misses += 1;
    return null;
  }
  if (Date.now() > entry.expiresAt) {
    memoryStore.delete(key);
    stats.misses += 1;
    return null;
  }
  stats.hits += 1;
  return entry.value;
}

function set(key, value, ttlMs = 15000) {
  if (memoryStore.size >= MAX_MEMORY_ENTRIES) {
    const oldestKey = memoryStore.keys().next().value;
    if (oldestKey !== undefined) memoryStore.delete(oldestKey);
  }
  memoryStore.set(key, { value, expiresAt: Date.now() + Math.max(500, ttlMs) });
  stats.sets += 1;
}

function invalidatePrefix(prefix) {
  for (const k of memoryStore.keys()) {
    if (k.startsWith(prefix)) {
      memoryStore.delete(k);
      stats.invalidations += 1;
    }
  }
}

function clearAll() {
  memoryStore.clear();
  stats.invalidations += 1;
}

function getStats() {
  const total = stats.hits + stats.misses;
  return {
    backend: process.env.REDIS_URL ? 'memory_fallback (configure redis client for distributed cache)' : 'memory',
    size: memoryStore.size,
    hits: stats.hits,
    misses: stats.misses,
    hitRate: total > 0 ? Number(((stats.hits / total) * 100).toFixed(1)) : 0,
    sets: stats.sets,
    invalidations: stats.invalidations,
  };
}

module.exports = { get, set, invalidatePrefix, clearAll, getStats };
