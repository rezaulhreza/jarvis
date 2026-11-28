import { lazy, Suspense, useEffect, useState } from 'react'
import { ArrowLeft, ChevronRight, ExternalLink, File, Folder, FolderOpen, Globe, Info, PanelRight, RotateCw, SquareTerminal, X } from 'lucide-react'
import clsx from 'clsx'
import { api, ApiError } from '../lib/api'
import type { ChatInfo, FileText, FileTree } from '../lib/api'
import { compactNumber, shortPath } from '../lib/format'
import { actions, useStore } from '../lib/store'
import type { ToolPane } from '../lib/store'
import { Menu } from './Menu'

// The panes on the right of the chat: Files, Browser and Terminal. Each works in the folder of the open chat.

const TerminalPane = lazy(() => import('./Terminal'))

const TITLES: Record<ToolPane, string> = { files: 'Files', browser: 'Browser', terminal: 'Terminal', info: 'Info' }
const ICONS = { files: FolderOpen, browser: Globe, terminal: SquareTerminal, info: Info }
const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)
const SHORTCUTS: Record<ToolPane, string> = isMac
  ? { files: '⇧⌘F', browser: '⇧⌘B', terminal: '⌘J', info: '' }
  : { files: 'Ctrl+Shift+F', browser: 'Ctrl+Shift+B', terminal: 'Ctrl+J', info: '' }

/** The folder the panes work in: the open chat's, else the open project, else the folder Jarvis started in. */
function usePaneFolder(): string | null {
  return useStore((state) => {
    const id = state.main.activeId
    return (id ? state.known[id]?.cwd ?? state.sessions.find((item) => item.id === id)?.cwd : null) ?? state.project ?? state.app?.cwd ?? null
  })
}

/** The button that opens a pane, with the keyboard shortcut of each. */
export function PaneLauncher() {
  const [open, setOpen] = useState(false)
  const current = useStore((state) => state.tool)
  return (
    <Menu open={open} onOpen={setOpen} below label="Open a pane" value={current ?? ''}
      onPick={(value) => actions.toggleTool(value as ToolPane)}
      options={(['files', 'browser', 'terminal', 'info'] as ToolPane[]).map((kind) => ({ value: kind, label: TITLES[kind],
        detail: SHORTCUTS[kind] || 'Folder, context use and connectors' }))}>
      <PanelRight size={16} aria-hidden />
    </Menu>
  )
}

// --- Files ---------------------------------------------------------------------

function Branch({ root, path, depth, onOpen }: { root: string; path: string; depth: number; onOpen: (path: string) => void }) {
  const [tree, setTree] = useState<FileTree | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true
    api.fileTree(root, path).then((found) => { if (live) setTree(found) })
      .catch((problem) => { if (live) setError(problem instanceof ApiError ? problem.message : String(problem)) })
    return () => { live = false }
  }, [root, path])
  if (error) return <div className="px-3 py-1 text-[12.5px] text-danger" style={{ paddingLeft: 12 + depth * 14 }}>{error}</div>
  if (!tree) return <div className="px-3 py-1 text-[12.5px] text-muted" style={{ paddingLeft: 12 + depth * 14 }}>Loading…</div>
  return (
    <ul>
      {tree.entries.map((entry) => <Leaf key={entry.path} root={root} entry={entry} depth={depth} onOpen={onOpen} />)}
      {!tree.entries.length && <li className="py-1 text-[12.5px] text-muted" style={{ paddingLeft: 12 + depth * 14 }}>Empty folder</li>}
      {tree.more > 0 && <li className="py-1 text-[12.5px] text-muted" style={{ paddingLeft: 12 + depth * 14 }}>{tree.more} more not shown</li>}
    </ul>
  )
}

function Leaf({ root, entry, depth, onOpen }: { root: string; entry: FileTree['entries'][number]; depth: number; onOpen: (path: string) => void }) {
  const [open, setOpen] = useState(false)
  return (
    <li>
      <button type="button" aria-expanded={entry.dir ? open : undefined}
        onClick={() => (entry.dir ? setOpen(!open) : onOpen(entry.path))}
        className="flex w-full items-center gap-1.5 py-[3px] pr-2 text-left text-[13px] hover:bg-sunken" style={{ paddingLeft: 8 + depth * 14 }}>
        {entry.dir ? <ChevronRight size={12} className={clsx('shrink-0 text-muted transition-transform', open && 'rotate-90')} aria-hidden />
          : <span className="w-3 shrink-0" />}
        {entry.dir ? <Folder size={14} className="shrink-0 text-muted" aria-hidden /> : <File size={14} className="shrink-0 text-muted" aria-hidden />}
        <span className="min-w-0 truncate">{entry.name}</span>
      </button>
      {entry.dir && open && <Branch root={root} path={entry.path} depth={depth + 1} onOpen={onOpen} />}
    </li>
  )
}

function Viewer({ root, path }: { root: string; path: string }) {
  const [file, setFile] = useState<FileText | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true // the viewer is keyed by the file, so a new file starts with empty state
    api.readFile(root, path).then((found) => { if (live) setFile(found) })
      .catch((problem) => { if (live) setError(problem instanceof ApiError ? problem.message : String(problem)) })
    return () => { live = false }
  }, [root, path])
  const lines = file && !file.binary ? file.text.split('\n') : []
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex h-9 shrink-0 items-center gap-1 border-b border-line px-1.5">
        <button type="button" className="icon-btn !h-7 !w-7" aria-label="Back to the file list" onClick={() => actions.openFile(null)}><ArrowLeft size={15} /></button>
        <span className="mono min-w-0 flex-1 truncate text-[12.5px]" title={path}>{path}</span>
      </div>
      <div className="min-h-0 flex-1 overflow-auto bg-sunken">
        {error && <p className="px-3 py-2 text-[13px] text-danger">{error}</p>}
        {!file && !error && <p className="px-3 py-2 text-[13px] text-muted">Loading…</p>}
        {file?.binary && <p className="px-3 py-2 text-[13px] text-muted">This file is not text, so it is not shown here.</p>}
        {lines.length > 0 && (
          <pre className="mono py-2 text-[12.5px] leading-[1.55]">
            {lines.map((line, index) => (
              <div key={index} className="flex">
                <span className="w-12 shrink-0 select-none pr-3 text-right text-muted">{index + 1}</span>
                <span className="whitespace-pre pr-3">{line || ' '}</span>
              </div>
            ))}
          </pre>
        )}
        {file?.truncated && <p className="px-3 pb-2 text-[12.5px] text-muted">Only the start of this file is shown.</p>}
      </div>
    </div>
  )
}

function FilesPane({ folder }: { folder: string | null }) {
  const path = useStore((state) => state.filePath)
  if (!folder) return <p className="px-3 py-3 text-[13px] text-muted">Open a project to see its files.</p>
  if (path) return <Viewer key={`${folder}:${path}`} root={folder} path={path} />
  return (
    <div className="min-h-0 flex-1 overflow-y-auto py-1">
      <div className="mono truncate px-3 pb-1 text-[12px] text-muted" title={folder}>{shortPath(folder)}</div>
      <Branch key={folder} root={folder} path="" depth={0} onOpen={(file) => actions.openFile(file)} />
    </div>
  )
}

// --- Browser -------------------------------------------------------------------

const BROWSER_KEY = 'jarvis.browserUrl'

/** Only pages on this machine: a dev server, a local tool. */
function localUrl(text: string): string | null {
  const value = /^[a-z]+:\/\//i.test(text.trim()) ? text.trim() : `http://${text.trim()}`
  try {
    const url = new URL(value)
    return (url.protocol === 'http:' || url.protocol === 'https:') && ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname) ? url.href : null
  } catch { return null }
}

type DesktopApi = { open_page?: (url: string) => Promise<boolean> }
const desktop = () => (window as unknown as { pywebview?: { api?: DesktopApi } }).pywebview?.api

function BrowserPane() {
  const [address, setAddress] = useState(() => { try { return localStorage.getItem(BROWSER_KEY) ?? 'http://localhost:3000' } catch { return 'http://localhost:3000' } })
  const [page, setPage] = useState<string | null>(() => localUrl(address))
  const [problem, setProblem] = useState('')
  const [reload, setReload] = useState(0)

  function go(event?: React.FormEvent) {
    event?.preventDefault()
    const url = localUrl(address)
    if (!url) return setProblem('The browser pane opens pages on this computer only, for example localhost:5173.')
    setProblem('')
    setAddress(url)
    setPage(url)
    setReload(reload + 1)
    try { localStorage.setItem(BROWSER_KEY, url) } catch { /* storage is blocked */ }
  }

  function openOutside() {
    if (!page) return
    const window_ = desktop()
    if (window_?.open_page) void window_.open_page(page)
    else window.open(page, '_blank', 'noopener')
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <form onSubmit={go} className="flex h-10 shrink-0 items-center gap-1 border-b border-line px-1.5">
        <button type="button" className="icon-btn !h-7 !w-7" aria-label="Reload" title="Reload" onClick={() => setReload(reload + 1)} disabled={!page}><RotateCw size={14} /></button>
        <input className="field mono !h-7 min-w-0 flex-1 !text-[12.5px]" value={address} onChange={(event) => setAddress(event.target.value)}
          aria-label="Address" spellCheck={false} placeholder="localhost:5173" />
        <button type="button" className="icon-btn !h-7 !w-7" aria-label={desktop()?.open_page ? 'Open in its own window' : 'Open in a new tab'}
          title={desktop()?.open_page ? 'Open in its own window' : 'Open in a new tab'} onClick={openOutside} disabled={!page}><ExternalLink size={14} /></button>
      </form>
      {problem && <p className="border-b border-line bg-warn-soft px-3 py-1.5 text-[12.5px]" role="alert">{problem}</p>}
      {page ? (
        <iframe key={`${page}#${reload}`} src={page} title="Browser" className="min-h-0 flex-1 border-0 bg-white"
          sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-modals allow-downloads" />
      ) : <p className="px-3 py-3 text-[13px] text-muted">Type the address of a page on this computer.</p>}
      <p className="shrink-0 border-t border-line px-3 py-1 text-[11.5px] text-muted">A page that refuses to load in a frame opens with the button next to the address.</p>
    </div>
  )
}

// --- Info ----------------------------------------------------------------------

const PARTS = [
  { key: 'messages', label: 'Messages', className: 'bg-accent' },
  { key: 'system', label: 'System prompt', className: 'bg-ink-2' },
  { key: 'tools', label: 'Tools', className: 'bg-muted' },
  { key: 'memory', label: 'Memory and skills', className: 'bg-line-strong' },
] as const

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex gap-3 py-1 text-[13px]">
      <dt className="w-16 shrink-0 text-muted">{label}</dt>
      <dd className="min-w-0 flex-1 [overflow-wrap:anywhere]">{children}</dd>
    </div>
  )
}

/** Where the chat works, how full its context is (with an estimated breakdown) and the connectors. */
function InfoPane({ folder }: { folder: string | null }) {
  const sessionId = useStore((state) => state.main.activeId)
  const busy = useStore((state) => Boolean(sessionId && state.busy[sessionId]))
  const [info, setInfo] = useState<ChatInfo | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    if (busy) return // read again when the turn ends, with the provider's new numbers
    let live = true
    api.info(sessionId, folder).then((found) => { if (live) { setInfo(found); setError('') } })
      .catch((problem) => { if (live) setError(problem instanceof ApiError ? problem.message : String(problem)) })
    return () => { live = false }
  }, [sessionId, folder, busy])
  if (error) return <p className="px-3 py-3 text-[13px] text-danger">{error}</p>
  if (!info) return <p className="px-3 py-3 text-[13px] text-muted">Loading…</p>
  const { context } = info
  const parts = context.parts
  const estimated = parts.messages + parts.system + parts.tools + parts.memory
  // A reported total below the estimate left something out (some servers count only the new tokens): use the estimate.
  const measured = context.measured && (context.used ?? 0) >= estimated
  const used = measured ? context.used as number : estimated
  const window_ = context.window
  const scale = Math.max(window_ ?? 0, used, 1)
  const free = window_ ? Math.max(0, window_ - used) : null
  return (
    <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-3">
      <section aria-labelledby="info-environment">
        <h2 id="info-environment" className="mb-1 text-[12.5px] font-medium text-muted">Environment</h2>
        <dl>
          <Row label="Project">{info.project ?? 'No project'}</Row>
          <Row label="Folder"><span className="mono text-[12.5px]" title={info.folder}>{shortPath(info.folder)}</span></Row>
          <Row label="Branch">{info.branch ? <span className="mono text-[12.5px]">{info.branch}</span> : <span className="text-muted">Not a git folder</span>}</Row>
          {info.model && <Row label="Model">{info.model}</Row>}
        </dl>
      </section>
      <section aria-labelledby="info-context">
        <h2 id="info-context" className="mb-1.5 text-[12.5px] font-medium text-muted">Context</h2>
        <div className="text-[13px]">
          {compactNumber(used)} {window_ ? `of ${compactNumber(window_)} tokens used` : 'tokens used'}
          {!measured && <span className="text-muted"> (estimated)</span>}
        </div>
        <div className="mt-2 flex h-2 overflow-hidden rounded-full bg-sunken" role="img"
          aria-label={PARTS.map((part) => `${part.label} ${compactNumber(parts[part.key])}`).join(', ') + (free !== null ? `, free ${compactNumber(free)}` : '')}>
          {PARTS.map((part) => (
            <span key={part.key} className={part.className} style={{ width: `${(parts[part.key] / scale) * 100}%` }} />
          ))}
        </div>
        <ul className="mt-2 space-y-0.5 text-[12.5px]">
          {PARTS.map((part) => (
            <li key={part.key} className="flex items-center gap-2">
              <span className={clsx('h-2 w-2 rounded-sm', part.className)} aria-hidden />
              <span className="flex-1 text-ink-2">{part.label}</span>
              <span className="tabular-nums text-muted">{compactNumber(parts[part.key])}</span>
            </li>
          ))}
          {free !== null && (
            <li className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-sm border border-line bg-sunken" aria-hidden />
              <span className="flex-1 text-ink-2">Free</span>
              <span className="tabular-nums text-muted">{compactNumber(free)}</span>
            </li>
          )}
        </ul>
        <p className="mt-1.5 text-[11.5px] text-muted">
          {measured ? 'The parts are estimates. The total is what the model reported after the last answer.' : 'All numbers are estimates.'}
          {!window_ && ' The model did not report its context size.'}
        </p>
      </section>
      <section aria-labelledby="info-connectors">
        <h2 id="info-connectors" className="mb-1 text-[12.5px] font-medium text-muted">Connectors</h2>
        {info.connectors.length ? (
          <ul className="space-y-0.5 text-[13px]">
            {info.connectors.map((row) => (
              <li key={row.name} className="flex items-center gap-2" title={row.error || undefined}>
                <span className={clsx('h-2 w-2 shrink-0 rounded-full', row.ready ? 'bg-ok' : row.error ? 'bg-danger' : 'bg-line-strong')} aria-hidden />
                <span className="min-w-0 flex-1 truncate">{row.name}</span>
                <span className="text-[12px] text-muted">{row.ready ? `${row.tools} tools` : row.error ? 'Not available' : 'Not started'}</span>
              </li>
            ))}
          </ul>
        ) : <p className="text-[13px] text-muted">No connectors. Add them in Settings.</p>}
      </section>
    </div>
  )
}

// --- the pane area -------------------------------------------------------------

/** The right-hand pane area: tabs for the open panes and the one in front. A terminal stays alive behind its tab. */
export function ToolPanes() {
  const tools = useStore((state) => state.tools)
  const current = useStore((state) => state.tool)
  const folder = usePaneFolder()
  const withSide = useStore((state) => state.side !== null)
  if (!tools.length || !current) return null
  return (
    <aside aria-label="Panes" className={clsx('flex min-w-0 flex-col border-l border-line bg-bg max-lg:fixed max-lg:inset-0 max-lg:z-30 lg:shrink-0',
      withSide ? 'lg:w-[min(32%,30rem)]' : 'lg:w-[min(42%,36rem)]')}>
      <div role="tablist" aria-label="Panes" className="chrome flex h-11 shrink-0 items-center gap-0.5 border-b border-line px-1.5">
        {tools.map((kind) => {
          const Icon = ICONS[kind]
          return (
            <div key={kind} className={clsx('group flex items-center rounded-md', kind === current ? 'bg-sunken' : 'hover:bg-sunken')}>
              <button type="button" role="tab" aria-selected={kind === current} onClick={() => actions.showTool(kind)}
                title={SHORTCUTS[kind] ? `${TITLES[kind]} (${SHORTCUTS[kind]})` : TITLES[kind]}
                className={clsx('flex items-center gap-1.5 py-1 pl-2 pr-1 text-[13px]', kind === current ? 'font-medium' : 'text-ink-2')}>
                <Icon size={14} aria-hidden /> {TITLES[kind]}
              </button>
              <button type="button" className="icon-btn !h-6 !w-6" aria-label={`Close ${TITLES[kind]}`} onClick={() => actions.closeTool(kind)}><X size={12} /></button>
            </div>
          )
        })}
      </div>
      {current === 'files' && <FilesPane folder={folder} />}
      {current === 'browser' && <BrowserPane />}
      {current === 'info' && <InfoPane folder={folder} />}
      {tools.includes('terminal') && (
        <div className={clsx('min-h-0 flex-1 flex-col', current === 'terminal' ? 'flex' : 'hidden')}>
          <Suspense fallback={<p className="px-3 py-3 text-[13px] text-muted">Starting the terminal…</p>}>
            <TerminalPane folder={folder} />
          </Suspense>
        </div>
      )}
    </aside>
  )
}
