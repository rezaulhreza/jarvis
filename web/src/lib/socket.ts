import type { ServerEvent } from './types'

type Listener = (event: ServerEvent) => void
type StatusListener = (online: boolean) => void

/** One WebSocket to the server that reconnects with backoff and says when it is back. */
export class Socket {
  private socket: WebSocket | null = null
  private attempts = 0
  private timer: number | undefined
  private closed = false
  private outbox: string[] = []
  private onEvent: Listener
  private onStatus: StatusListener
  online = false

  constructor(onEvent: Listener, onStatus: StatusListener) {
    this.onEvent = onEvent
    this.onStatus = onStatus
  }

  connect(): void {
    this.closed = false
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
    const socket = new WebSocket(`${scheme}://${location.host}/ws`)
    this.socket = socket
    socket.onopen = () => {
      this.attempts = 0
      this.online = true
      for (const message of this.outbox.splice(0)) socket.send(message)
      this.onStatus(true)
    }
    socket.onmessage = (message) => {
      try {
        this.onEvent(JSON.parse(message.data))
      } catch { /* not JSON: nothing the UI can use */ }
    }
    socket.onclose = () => {
      if (this.socket !== socket) return
      const wasOnline = this.online
      this.online = false
      if (wasOnline || this.attempts === 0) this.onStatus(false)
      if (this.closed) return
      const delay = Math.min(500 * 2 ** this.attempts, 8000)
      this.attempts += 1
      this.timer = window.setTimeout(() => this.connect(), delay)
    }
    socket.onerror = () => socket.close()
  }

  /** Send now, or as soon as the connection is back. */
  send(message: Record<string, unknown>): void {
    const data = JSON.stringify(message)
    if (this.socket && this.socket.readyState === WebSocket.OPEN) this.socket.send(data)
    else this.outbox.push(data)
  }

  /** Send only if connected. For messages that make no sense later (approve, cancel). */
  sendNow(message: Record<string, unknown>): boolean {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return false
    this.socket.send(JSON.stringify(message))
    return true
  }

  close(): void {
    this.closed = true
    window.clearTimeout(this.timer)
    this.socket?.close()
  }
}
