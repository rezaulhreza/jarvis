import { useEffect, useRef, useState } from 'react'
import { RotateCcw } from 'lucide-react'
import { Terminal as XTerm } from '@xterm/xterm'
import { FitAddon } from '@xterm/addon-fit'
import '@xterm/xterm/css/xterm.css'

// A real shell over /ws/terminal. The server opens it only for a page on this machine.

function colour(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

function themeOf() {
  return { background: colour('--sunken'), foreground: colour('--ink'), cursor: colour('--ink'), selectionBackground: colour('--accent-soft') }
}

export default function TerminalPane({ folder }: { folder: string | null }) {
  const host = useRef<HTMLDivElement>(null)
  const [state, setState] = useState<'connecting' | 'open' | 'closed'>('connecting')
  const [message, setMessage] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const element = host.current
    if (!element) return
    const term = new XTerm({ fontFamily: 'IBM Plex Mono, ui-monospace, monospace', fontSize: 12.5, cursorBlink: true, theme: themeOf(), scrollback: 5000 })
    const fit = new FitAddon()
    term.loadAddon(fit)
    term.open(element)
    fit.fit()
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
    const query = new URLSearchParams({ cols: String(term.cols), rows: String(term.rows), ...(folder ? { cwd: folder } : {}) })
    const socket = new WebSocket(`${scheme}://${location.host}/ws/terminal?${query}`)
    const send = (payload: unknown) => { if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(payload)) }
    socket.onopen = () => { setState('open'); setMessage(''); term.focus() }
    socket.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data) as { type: string; data?: string; message?: string }
        if (data.type === 'output' && data.data) term.write(data.data)
        if (data.type === 'exit') { setState('closed'); setMessage(data.message ?? 'The shell exited.') }
      } catch { /* not JSON */ }
    }
    socket.onclose = (event) => {
      setState('closed')
      setMessage((current) => current || (event.code === 1008 ? 'The terminal is only for this computer.' : 'The terminal closed.'))
    }
    const typed = term.onData((data) => send({ type: 'input', data }))
    const sized = term.onResize(({ cols, rows }) => send({ type: 'resize', cols, rows }))
    const observer = new ResizeObserver(() => { try { fit.fit() } catch { /* hidden */ } })
    observer.observe(element)
    const scheme_ = window.matchMedia('(prefers-color-scheme: dark)')
    const retheme = () => { term.options.theme = themeOf() }
    scheme_.addEventListener('change', retheme)
    const themeWatch = new MutationObserver(retheme)
    themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] })
    return () => {
      typed.dispose(); sized.dispose(); observer.disconnect(); themeWatch.disconnect()
      scheme_.removeEventListener('change', retheme)
      socket.close()
      term.dispose()
    }
  }, [folder, attempt])

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-sunken">
      <div ref={host} className="min-h-0 flex-1 px-2 py-1.5" aria-label="Terminal" />
      {state === 'closed' && (
        <div className="flex shrink-0 items-center gap-2 border-t border-line px-3 py-1.5 text-[12.5px] text-muted" role="status">
          <span className="min-w-0 flex-1 truncate">{message}</span>
          <button type="button" className="btn btn-sm" onClick={() => { setState('connecting'); setMessage(''); setAttempt(attempt + 1) }}>
            <RotateCcw size={13} aria-hidden /> Start again
          </button>
        </div>
      )}
    </div>
  )
}
