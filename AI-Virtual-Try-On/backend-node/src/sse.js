// Server-Sent Events (SSE) manager for per-job live progress & connection recovery

class SSEManager {
  constructor() {
    // Map<jobId, Set<express.Response>>
    this.clients = new Map();
  }

  addClient(jobId, res, initialSnapshot = null) {
    res.writeHead(200, {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });

    if (!this.clients.has(jobId)) {
      this.clients.set(jobId, new Set());
    }
    this.clients.get(jobId).add(res);

    // Send immediate snapshot on connect/reconnect for connection recovery
    if (initialSnapshot) {
      this.sendToClient(res, 'snapshot', initialSnapshot);
    } else {
      res.write(': connected\n\n');
    }

    const heartbeat = setInterval(() => {
      if (!res.writableEnded) {
        res.write(': heartbeat\n\n');
      }
    }, 15000);

    res.on('close', () => {
      clearInterval(heartbeat);
      const set = this.clients.get(jobId);
      if (set) {
        set.delete(res);
        if (set.size === 0) {
          this.clients.delete(jobId);
        }
      }
    });
  }

  sendToClient(res, eventName, data) {
    if (res.writableEnded) return;
    res.write(`event: ${eventName}\n`);
    res.write(`data: ${JSON.stringify(data)}\n\n`);
  }

  broadcast(jobId, eventName, data) {
    const set = this.clients.get(jobId);
    if (!set || set.size === 0) return;
    for (const res of set) {
      this.sendToClient(res, eventName, data);
    }
  }
}

module.exports = new SSEManager();
