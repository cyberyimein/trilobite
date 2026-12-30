import { existsSync, watch, type FSWatcher } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import { basename, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { config } from '../../src/config/config.ts'
import { RunIndex, isValidRunId } from './run-index.ts'

export type DashboardOptions = {
  port?: number
  runsDir?: string
  heartbeatMs?: number
  watchDebounceMs?: number
  resyncIntervalMs?: number
  maxDetailCache?: number
  concurrency?: number
  maxPendingBytesPerClient?: number
}

const webDir = new URL('../web/', import.meta.url)
const webDirPath = fileURLToPath(webDir)
const htmlPath = fileURLToPath(new URL('index.html', webDir))
const faviconPath = fileURLToPath(new URL('favicon.svg', webDir))

const WEB_MIME_TYPES: Record<string, string> = {
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.svg': 'image/svg+xml; charset=utf-8',
  '.html': 'text/html; charset=utf-8',
}

function sendJson(res: ServerResponse, status: number, body: unknown) {
  const payload = JSON.stringify(body)
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-cache',
  })
  res.end(payload)
}

function decodeSegment(raw: string): string | null {
  try {
    return decodeURIComponent(raw)
  } catch {
    return null
  }
}

export class DashboardServer {
  private server?: Server
  private watcher?: FSWatcher
  private clients = new Set<ServerResponse>()
  private heartbeat?: NodeJS.Timeout
  private resyncTimer?: NodeJS.Timeout
  private debounceTimer?: NodeJS.Timeout
  private pendingRunIds = new Set<string>()
  private lastResyncSnapshot = ''
  private resyncInFlight = false
  private closed = false

  private readonly port: number
  private readonly runsDir: string
  private readonly heartbeatMs: number
  private readonly watchDebounceMs: number
  private readonly resyncIntervalMs: number
  private readonly maxPendingBytesPerClient: number
  private readonly index: RunIndex

  constructor(options: DashboardOptions = {}) {
    this.port = options.port ?? config.dashboardPort ?? 3456
    this.runsDir = options.runsDir ?? 'runs'
    this.heartbeatMs = options.heartbeatMs ?? 15000
    this.watchDebounceMs = options.watchDebounceMs ?? 80
    this.resyncIntervalMs = options.resyncIntervalMs ?? 3000
    this.maxPendingBytesPerClient = options.maxPendingBytesPerClient ?? 256 * 1024
    this.index = new RunIndex({
      runsDir: this.runsDir,
      concurrency: options.concurrency,
      maxDetailCache: options.maxDetailCache,
    })
  }

  getIndex(): RunIndex {
    return this.index
  }

  get activeClientCount(): number {
    return this.clients.size
  }

  async start(): Promise<{ url: string; port: number }> {
    this.closed = false
    const server = createServer((req, res) => {
      void this.handle(req, res).catch((err) => {
        if (!res.headersSent) {
          sendJson(res, 500, { error: String(err) })
        } else if (!res.writableEnded) {
          res.end()
        }
      })
    })
    this.server = server
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(this.port, '127.0.0.1', () => {
        server.off('error', reject)
        resolve()
      })
    })
    const addr = server.address()
    const port = typeof addr === 'object' && addr ? addr.port : this.port

    this.attachWatcher()

    this.heartbeat = setInterval(() => {
      this.broadcastRaw(': ping\n\n')
    }, this.heartbeatMs)
    this.heartbeat.unref()

    if (this.resyncIntervalMs > 0) {
      this.resyncTimer = setInterval(() => {
        void this.fallbackResync()
      }, this.resyncIntervalMs)
      this.resyncTimer.unref()
    }

    return { url: `http://127.0.0.1:${port}`, port }
  }

  async close(): Promise<void> {
    this.closed = true
    if (this.debounceTimer) {
      clearTimeout(this.debounceTimer)
      this.debounceTimer = undefined
    }
    if (this.resyncTimer) {
      clearInterval(this.resyncTimer)
      this.resyncTimer = undefined
    }
    if (this.heartbeat) {
      clearInterval(this.heartbeat)
      this.heartbeat = undefined
    }
    if (this.watcher) {
      this.watcher.close()
      this.watcher = undefined
    }
    for (const client of this.clients) {
      client.end()
    }
    this.clients.clear()
    this.pendingRunIds.clear()
    const server = this.server
    this.server = undefined
    if (!server) return
    await new Promise<void>((resolve, reject) => {
      server.close((err) => (err ? reject(err) : resolve()))
    })
  }

  notifyRunsChanged(runIds: string[]): void {
    for (const id of runIds) this.pendingRunIds.add(id)
    if (this.debounceTimer) return
    this.debounceTimer = setTimeout(() => {
      this.debounceTimer = undefined
      if (this.closed || this.pendingRunIds.size === 0) return
      const batch = [...this.pendingRunIds]
      this.pendingRunIds.clear()
      for (const id of batch) {
        if (id !== '*') this.index.invalidate(id)
      }
      this.broadcast({ type: 'runs_changed', runIds: batch })
    }, this.watchDebounceMs)
    this.debounceTimer.unref()
  }

  private attachWatcher() {
    if (this.watcher || this.closed || !existsSync(this.runsDir)) return
    const runsDirBase = basename(this.runsDir)
    const onFsEvent = (_eventType: string, filename: string | Buffer | null) => {
      if (this.closed) return
      const name = typeof filename === 'string' ? filename : filename?.toString('utf8') ?? ''
      const firstSeg = name.split(/[\\/]/)[0]
      if (firstSeg && firstSeg === runsDirBase && !name.includes('/') && !name.includes('\\')) {
        // macOS FSEvents occasionally emits the watched directory's own basename on dir metadata touch.
        return
      }
      if (firstSeg && isValidRunId(firstSeg)) {
        this.notifyRunsChanged([firstSeg])
      } else {
        this.notifyRunsChanged(['*'])
      }
    }
    try {
      this.watcher = watch(this.runsDir, { recursive: true }, onFsEvent)
      this.watcher.on('error', () => {
        this.watcher?.close()
        this.watcher = undefined
      })
    } catch {
      try {
        this.watcher = watch(this.runsDir, onFsEvent)
        this.watcher.on('error', () => {
          this.watcher?.close()
          this.watcher = undefined
        })
      } catch {
        this.watcher = undefined
      }
    }
  }

  private async fallbackResync() {
    if (this.closed || this.resyncInFlight) return
    if (!this.watcher && existsSync(this.runsDir)) this.attachWatcher()
    if (this.clients.size === 0) return
    this.resyncInFlight = true
    try {
      const runs = await this.index.listRuns()
      const sig = runs.map((r) => `${r.id}:${r.status}:${r.wallMs}:${r.frames}`).join('|')
      if (this.lastResyncSnapshot && sig !== this.lastResyncSnapshot) {
        this.broadcast({ type: 'runs_changed', runIds: ['*'] })
      }
      this.lastResyncSnapshot = sig
    } catch {
      // Ignore transient filesystem errors during background resync.
    } finally {
      this.resyncInFlight = false
    }
  }

  private broadcast(payload: Record<string, unknown>): void {
    this.broadcastRaw(`data: ${JSON.stringify(payload)}\n\n`)
  }

  private broadcastRaw(chunk: string): void {
    for (const client of [...this.clients]) {
      if (client.writableEnded || client.destroyed || client.writableLength > this.maxPendingBytesPerClient) {
        this.dropClient(client)
        continue
      }
      try {
        const ok = client.write(chunk)
        if (!ok && client.writableLength > this.maxPendingBytesPerClient) {
          this.dropClient(client)
        }
      } catch {
        this.dropClient(client)
      }
    }
  }

  private dropClient(client: ServerResponse): void {
    this.clients.delete(client)
    if (!client.destroyed) {
      client.destroy()
    }
  }

  private async handle(req: IncomingMessage, res: ServerResponse) {
    if (req.method !== 'GET') {
      sendJson(res, 405, { error: 'Method not allowed' })
      return
    }

    const rawPath = (req.url ?? '/').split('?')[0]

    if (rawPath === '/' || rawPath === '/index.html') {
      const html = await readFile(htmlPath, 'utf8')
      res.writeHead(200, {
        'Content-Type': 'text/html; charset=utf-8',
        'Cache-Control': 'no-cache',
      })
      res.end(html)
      return
    }

    if (rawPath === '/favicon.svg') {
      const svg = await readFile(faviconPath, 'utf8')
      res.writeHead(200, {
        'Content-Type': 'image/svg+xml; charset=utf-8',
        'Cache-Control': 'no-cache',
      })
      res.end(svg)
      return
    }

    if (rawPath.startsWith('/web/')) {
      const name = decodeSegment(rawPath.slice('/web/'.length))
      if (
        !name ||
        name.includes('/') ||
        name.includes('\\') ||
        name.includes('..') ||
        name.includes('\0') ||
        basename(name) !== name
      ) {
        sendJson(res, 400, { error: 'Invalid asset path' })
        return
      }
      const mime = WEB_MIME_TYPES[extname(name)]
      if (!mime) {
        sendJson(res, 404, { error: 'Asset not found' })
        return
      }
      try {
        const content = await readFile(join(webDirPath, name), 'utf8')
        res.writeHead(200, {
          'Content-Type': mime,
          'Cache-Control': 'no-cache',
        })
        res.end(content)
      } catch {
        sendJson(res, 404, { error: 'Asset not found' })
      }
      return
    }

    if (rawPath === '/api/runs') {
      const runs = await this.index.listRuns()
      sendJson(res, 200, runs)
      return
    }

    if (rawPath === '/api/events' || rawPath === '/api/live') {
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      })
      res.write(': connected\n\n')
      this.clients.add(res)
      const cleanup = () => this.clients.delete(res)
      req.on('close', cleanup)
      res.on('close', cleanup)
      res.on('error', cleanup)
      return
    }

    if (rawPath.startsWith('/api/runs/')) {
      const parts = rawPath.slice('/api/runs/'.length).split('/')
      if (parts.length === 1) {
        const id = decodeSegment(parts[0])
        if (!id || !isValidRunId(id)) {
          sendJson(res, 400, { error: 'Invalid run id' })
          return
        }
        const detail = await this.index.getRunDetail(id)
        if (!detail) {
          sendJson(res, 404, { error: 'Run not found' })
          return
        }
        sendJson(res, 200, detail)
        return
      }

      if (parts.length === 3 && parts[1] === 'frames') {
        const id = decodeSegment(parts[0])
        const n = decodeSegment(parts[2])
        if (!id || !n || !isValidRunId(id) || !/^[1-9]\d*$/.test(n)) {
          sendJson(res, 400, { error: 'Invalid run id or frame number' })
          return
        }
        const jpeg = await this.index.readFrame(id, n)
        if (!jpeg) {
          sendJson(res, 404, { error: 'Frame not found' })
          return
        }
        res.writeHead(200, {
          'Content-Type': jpeg[0] === 0x89 && jpeg.toString('ascii', 1, 4) === 'PNG' ? 'image/png' : 'image/jpeg',
          'Cache-Control': 'public, max-age=60',
        })
        res.end(jpeg)
        return
      }

      if (parts.some((p) => p === '..' || p.includes('%2e') || p.includes('%2E'))) {
        sendJson(res, 400, { error: 'Invalid run id' })
        return
      }
    }

    sendJson(res, 404, { error: 'Not found' })
  }
}
