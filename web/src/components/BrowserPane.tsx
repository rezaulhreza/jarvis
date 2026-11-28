import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, ExternalLink, Loader2, MoreHorizontal, RotateCw, Search, X } from 'lucide-react'
import { Dialog } from './Dialog'
import { Menu } from './Menu'

// The Browser pane. In the desktop app on macOS a web view of its own sits over the pane and opens any site; it can
// also take sign-in cookies from the user's own browser. Elsewhere pages on this machine show in a frame, and other
// sites open in a window or tab of their own, because most sites refuse to load in a frame.

const BROWSER_KEY = 'jarvis.browserUrl'
const LOCAL_HOSTS = ['localhost', '127.0.0.1', '[::1]']

type Rect = { x: number; y: number; width: number; height: number }
type PageState = { url: string; title: string; back: boolean; forward: boolean; loading: boolean }
type Source = { id: string; name: string; kind: string }
type Site = { site: string; count: number }
type DesktopApi = {
  open_page?: (url: string) => Promise<boolean>
  browser_info?: () => Promise<{ embedded: boolean; cookies: boolean }>
  browser_open?: (url: string, rect: Rect) => Promise<boolean>
  browser_place?: (rect: Rect) => Promise<void>
  browser_hide?: () => Promise<void>
  browser_go?: (action: 'back' | 'forward' | 'reload' | 'stop') => Promise<void>
  browser_state?: () => Promise<PageState>
  cookie_sources?: () => Promise<Source[]>
  cookie_sites?: (source: string) => Promise<{ sites?: Site[]; error?: string }>
  cookie_import?: (source: string, sites: string[]) => Promise<{ imported?: number; skipped?: number; cancelled?: boolean; error?: string }>
  cookie_clear?: () => Promise<{ removed?: number; cancelled?: boolean; error?: string }>
}
const desktop = () => (window as unknown as { pywebview?: { api?: DesktopApi } }).pywebview?.api

/** The address as a full http or https URL, or null. A bare word or phrase becomes a search. */
function toUrl(text: string): string | null {
  const value = text.trim()
  if (!value) return null
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(value) && (/\s/.test(value) || !/[.:]/.test(value)) && value !== 'localhost') {
    return `https://duckduckgo.com/?q=${encodeURIComponent(value)}`
  }
  try {
    const url = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(value) ? value : `${isLocal(`http://${value}`) ? 'http' : 'https'}://${value}`)
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : null
  } catch { return null }
}

function isLocal(url: string): boolean {
  try { return LOCAL_HOSTS.includes(new URL(url).hostname) } catch { return false }
}

function rectOf(element: HTMLElement): Rect {
  const box = element.getBoundingClientRect()
  return { x: box.left, y: box.top, width: box.width, height: box.height }
}

/** True when a menu or dialog of the Jarvis window covers the pane, so the web view must step out of its way. */
function covered(element: HTMLElement): boolean {
  const box = element.getBoundingClientRect()
  return Array.from(document.querySelectorAll<HTMLElement>('dialog[open], [role="menu"], [role="dialog"], [role="listbox"]')).some((overlay) => {
    if (element.contains(overlay)) return false
    const other = overlay.getBoundingClientRect()
    return other.width > 0 && other.left < box.right && other.right > box.left && other.top < box.bottom && other.bottom > box.top
  })
}

export function BrowserPane() {
  const [mode, setMode] = useState<'loading' | 'embedded' | 'window' | 'frame'>(() => desktop()?.browser_info ? 'loading' : desktop()?.open_page ? 'window' : 'frame')
  const [address, setAddress] = useState(() => { try { return localStorage.getItem(BROWSER_KEY) ?? '' } catch { return '' } })
  const [page, setPage] = useState<string | null>(() => toUrl(address))
  const [state, setState] = useState<PageState | null>(null)
  const [note, setNote] = useState('')
  const [reload, setReload] = useState(0)
  const [menu, setMenu] = useState(false)
  const [importing, setImporting] = useState(false)
  const area = useRef<HTMLDivElement>(null)
  const field = useRef<HTMLInputElement>(null)
  const shown = useRef(false)

  useEffect(() => {
    const bridge = desktop()
    if (!bridge?.browser_info) return
    void bridge.browser_info().then((info) => setMode(info.embedded ? 'embedded' : bridge.open_page ? 'window' : 'frame'))
      .catch(() => setMode(bridge.open_page ? 'window' : 'frame'))
  }, [])

  const remember = (url: string) => { try { localStorage.setItem(BROWSER_KEY, url) } catch { /* storage is blocked */ } }

  // The web view follows the pane: its place, its size, and whether anything covers it.
  const follow = useCallback(() => {
    const element = area.current
    const bridge = desktop()
    if (!element || !bridge || mode !== 'embedded' || !shown.current) return
    if (covered(element) || element.getBoundingClientRect().width < 2) void bridge.browser_hide?.()
    else void bridge.browser_place?.(rectOf(element))
  }, [mode])

  useEffect(() => {
    if (mode !== 'embedded') return
    const bridge = desktop()
    const element = area.current
    if (!bridge || !element) return
    let frame = 0
    const later = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(follow) }
    const sizes = new ResizeObserver(later)
    sizes.observe(element)
    const overlays = new MutationObserver(later)
    overlays.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['open'] })
    window.addEventListener('resize', later)
    const poll = window.setInterval(() => {
      if (!shown.current) return
      void bridge.browser_state?.().then((found) => {
        if (!found?.url) return
        setState(found)
        if (document.activeElement !== field.current) setAddress(found.url)
      }).catch(() => undefined)
    }, 600)
    if (page && !shown.current) {
      shown.current = true
      void bridge.browser_open?.(page, rectOf(element)).then(later)
    }
    return () => {
      cancelAnimationFrame(frame)
      sizes.disconnect()
      overlays.disconnect()
      window.removeEventListener('resize', later)
      window.clearInterval(poll)
      shown.current = false
      void bridge.browser_hide?.()
    }
    // Opening the saved page is for the first mount only; go() opens the next ones.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, follow])

  useEffect(() => { follow() }, [menu, importing, follow])

  function go(event?: React.FormEvent) {
    event?.preventDefault()
    const url = toUrl(address)
    if (!url) return setNote('Type a web address, for example example.com or localhost:5173.')
    setNote('')
    setAddress(url)
    remember(url)
    field.current?.blur()
    const bridge = desktop()
    if (mode === 'embedded' && bridge?.browser_open && area.current) {
      shown.current = true
      setPage(url)
      void bridge.browser_open(url, rectOf(area.current)).then(follow)
      return
    }
    if (isLocal(url)) {
      setPage(url)
      setReload(reload + 1)
      return
    }
    if (mode === 'window' && bridge?.open_page) {
      void bridge.open_page(url)
      setNote('Most sites do not load inside a pane, so this site opened in a window of its own.')
    } else {
      window.open(url, '_blank', 'noopener')
      setNote('Most sites do not load inside a pane, so this site opened in a new tab of your browser. The desktop app shows any site in the pane.')
    }
  }

  function step(action: 'back' | 'forward' | 'reload') {
    if (mode === 'embedded') void desktop()?.browser_go?.(action)
    else if (action === 'reload') setReload(reload + 1)
  }

  async function clearCookies() {
    const result = await desktop()?.cookie_clear?.()
    if (!result || result.cancelled) return
    setNote(result.error ?? (result.removed ? `Deleted ${result.removed} imported cookies. The pane browser is signed out of those sites.` : 'There are no imported cookies to delete.'))
  }

  function openOutside() {
    const url = state?.url || page
    if (!url) return
    const bridge = desktop()
    if (bridge?.open_page && mode !== 'embedded') void bridge.open_page(url)
    else window.open(url, '_blank', 'noopener')
  }

  const embedded = mode === 'embedded'
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <form onSubmit={go} className="flex h-10 shrink-0 items-center gap-0.5 border-b border-line px-1.5">
        {embedded && <>
          <button type="button" className="icon-btn !h-7 !w-7" aria-label="Back" title="Back" disabled={!state?.back} onClick={() => step('back')}><ArrowLeft size={14} /></button>
          <button type="button" className="icon-btn !h-7 !w-7" aria-label="Forward" title="Forward" disabled={!state?.forward} onClick={() => step('forward')}><ArrowRight size={14} /></button>
        </>}
        <button type="button" className="icon-btn !h-7 !w-7" aria-label="Reload" title="Reload" onClick={() => step('reload')} disabled={!page}>
          {state?.loading ? <Loader2 size={14} className="spin" /> : <RotateCw size={14} />}
        </button>
        <input ref={field} className="field mono !h-7 min-w-0 flex-1 !text-[12.5px]" value={address} onChange={(event) => setAddress(event.target.value)}
          onFocus={(event) => event.target.select()} aria-label="Address" spellCheck={false} placeholder={embedded ? 'Search or type a web address' : 'localhost:5173 or example.com'} />
        <button type="button" className="icon-btn !h-7 !w-7" aria-label="Open in your browser" title="Open in your browser" onClick={openOutside} disabled={!page}><ExternalLink size={14} /></button>
        {embedded && (
          <Menu open={menu} onOpen={setMenu} below label="Browser options" value=""
            onPick={(value) => { if (value === 'import') setImporting(true); else void clearCookies() }}
            options={[{ value: 'import', label: 'Import cookies…', detail: 'Sign in here with the sites you are signed in to in your own browser' },
              { value: 'clear', label: 'Clear imported cookies', detail: 'Sign the pane browser out of the sites you imported' }]}>
            <MoreHorizontal size={15} aria-hidden />
          </Menu>
        )}
      </form>
      {note && (
        <div className="flex items-start gap-2 border-b border-line bg-warn-soft px-3 py-1.5 text-[12.5px]" role="status">
          <span className="min-w-0 flex-1">{note}</span>
          <button type="button" className="icon-btn !h-5 !w-5" aria-label="Dismiss" onClick={() => setNote('')}><X size={12} /></button>
        </div>
      )}
      <div ref={area} className="relative min-h-0 flex-1 bg-white">
        {embedded ? (!page && <Start />) : page && isLocal(page) ? (
          <iframe key={`${page}#${reload}`} src={page} title="Browser" className="absolute inset-0 h-full w-full border-0 bg-white"
            sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-modals allow-downloads" />
        ) : <Start />}
      </div>
      {importing && <ImportCookies onClose={() => setImporting(false)} onDone={(text) => { setImporting(false); setNote(text); step('reload') }} />}
    </div>
  )
}

function Start() {
  return <p className="bg-bg px-3 py-3 text-[13px] text-muted">Type a web address or a search above.</p>
}

/** Pick a browser, then tick the sites to copy. Nothing is ticked at first. The values never reach this page. */
function ImportCookies({ onClose, onDone }: { onClose: () => void; onDone: (text: string) => void }) {
  const [sources, setSources] = useState<Source[] | null>(null)
  const [source, setSource] = useState<Source | null>(null)
  const [sites, setSites] = useState<Site[] | null>(null)
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const [filter, setFilter] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    void desktop()?.cookie_sources?.().then(setSources).catch(() => setSources([]))
  }, [])

  async function choose(next: Source) {
    setSource(next)
    setSites(null)
    setPicked(new Set())
    setError('')
    const found = await desktop()?.cookie_sites?.(next.id)
    if (found?.error) setError(found.error)
    setSites(found?.sites ?? [])
  }

  async function copy() {
    if (!source || !picked.size) return
    setBusy(true)
    setError('')
    try {
      const result = await desktop()?.cookie_import?.(source.id, Array.from(picked))
      if (!result || result.cancelled) return
      if (result.error) return setError(result.error)
      const skipped = result.skipped ? ` ${result.skipped} could not be read.` : ''
      onDone(`Imported ${result.imported ?? 0} cookies for ${Array.from(picked).join(', ')} from ${source.name}.${skipped}`)
    } finally { setBusy(false) }
  }

  const query = filter.trim().toLowerCase()
  const shown = (sites ?? []).filter((item) => !query || item.site.includes(query))
  return (
    <Dialog title="Import cookies" onClose={onClose} className="w-[30rem]">
      <div className="flex h-[min(32rem,calc(100dvh-5rem))] flex-col max-sm:h-full">
        {!source ? (
          <div className="min-h-0 flex-1 overflow-y-auto p-3">
            <p className="mb-3 text-[13.5px] text-ink-2">Choose the browser to copy sign-ins from. Jarvis copies cookies only for the sites you tick, into the pane browser only.</p>
            {sources === null && <p className="text-[13.5px] text-muted">Looking for browsers…</p>}
            {sources?.length === 0 && <p className="text-[13.5px] text-muted">Jarvis found no browser with cookies on this Mac.</p>}
            <ul>
              {sources?.map((item) => (
                <li key={item.id}>
                  <button type="button" onClick={() => void choose(item)}
                    className="flex w-full items-center rounded-md px-2 py-1.5 text-left text-[14px] hover:bg-sunken focus-visible:bg-sunken">{item.name}</button>
                </li>
              ))}
            </ul>
          </div>
        ) : <>
          <div className="flex shrink-0 items-center gap-2 border-b border-line px-3 py-2">
            <button type="button" className="icon-btn !h-7 !w-7" aria-label="Other browsers" title="Other browsers" onClick={() => setSource(null)}><ArrowLeft size={14} /></button>
            <span className="min-w-0 flex-1 truncate text-[13.5px] font-medium">{source.name}</span>
            <label className="relative">
              <Search size={13} className="absolute left-2 top-1/2 -translate-y-1/2 text-muted" aria-hidden />
              <input className="field !h-7 w-44 !pl-7 !text-[12.5px]" placeholder="Find a site" value={filter} onChange={(event) => setFilter(event.target.value)} data-autofocus aria-label="Find a site" />
            </label>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto p-1.5">
            {error && <p role="alert" className="m-1.5 text-[13.5px] text-danger">{error}</p>}
            {sites === null && <p className="m-1.5 text-[13.5px] text-muted">Reading the list of sites…</p>}
            {sites && !shown.length && !error && <p className="m-1.5 text-[13.5px] text-muted">No sites.</p>}
            <ul>
              {shown.map((item) => (
                <li key={item.site}>
                  <label className="flex cursor-pointer items-center gap-2.5 rounded-md px-2 py-1.5 text-[13.5px] hover:bg-sunken">
                    <input type="checkbox" checked={picked.has(item.site)} onChange={(event) => {
                      const next = new Set(picked)
                      if (event.target.checked) next.add(item.site)
                      else next.delete(item.site)
                      setPicked(next)
                    }} />
                    <span className="mono min-w-0 flex-1 truncate">{item.site}</span>
                    <span className="text-[12px] text-muted">{item.count}</span>
                  </label>
                </li>
              ))}
            </ul>
          </div>
        </>}
        <div className="flex shrink-0 items-center gap-2 border-t border-line px-3 py-2.5">
          <span className="min-w-0 flex-1 text-[12.5px] text-muted">{source?.kind === 'chromium' ? 'macOS asks for access to the browser’s key. That is expected.' : ''}</span>
          <button type="button" className="btn" onClick={onClose}>Cancel</button>
          <button type="button" className="btn btn-primary" disabled={!source || !picked.size || busy} onClick={() => void copy()}>
            {busy ? 'Importing…' : picked.size ? `Import ${picked.size} ${picked.size === 1 ? 'site' : 'sites'}` : 'Import'}
          </button>
        </div>
      </div>
    </Dialog>
  )
}
