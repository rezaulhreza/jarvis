import { useEffect, useRef, useState } from 'react'
import { Monitor, Moon, PanelLeft, Pencil, Search, Settings, SquarePen, Sun, Trash2 } from 'lucide-react'
import clsx from 'clsx'
import { relativeTime } from '../lib/format'
import { actions, useStore } from '../lib/store'
import { useTheme } from '../lib/theme'
import type { Session } from '../lib/types'

function Row({ session, active, busy }: { session: Session; active: boolean; busy: boolean }) {
  const [mode, setMode] = useState<'view' | 'rename' | 'delete'>('view')
  const [title, setTitle] = useState(session.title)
  const field = useRef<HTMLInputElement>(null)

  useEffect(() => { if (mode === 'rename') field.current?.select() }, [mode])

  function saveTitle() {
    const next = title.trim()
    if (next && next !== session.title) void actions.rename(session.id, next)
    setMode('view')
  }

  if (mode === 'rename') {
    return (
      <li className="px-2 py-0.5">
        <input ref={field} className="field !h-8 !text-[13.5px]" value={title} aria-label="Chat title"
          onChange={(event) => setTitle(event.target.value)} onBlur={saveTitle}
          onKeyDown={(event) => {
            if (event.key === 'Enter') saveTitle()
            if (event.key === 'Escape') { event.stopPropagation(); setTitle(session.title); setMode('view') }
          }} />
      </li>
    )
  }
  if (mode === 'delete') {
    return (
      <li className="mx-2 my-0.5 flex items-center gap-2 rounded-md bg-danger-soft px-2 py-1.5 text-[13px]">
        <span className="min-w-0 flex-1 truncate">Delete this chat?</span>
        <button type="button" autoFocus className="btn btn-sm btn-danger" onClick={() => void actions.remove(session.id)}>Delete</button>
        <button type="button" className="btn btn-sm" onClick={() => setMode('view')}>Keep</button>
      </li>
    )
  }
  return (
    <li className="group relative px-2">
      <button type="button" onClick={() => void actions.open(session.id)} aria-current={active ? 'page' : undefined}
        className={clsx('flex w-full items-center gap-2 rounded-md py-1.5 pl-2.5 pr-2 text-left text-[13.5px]',
          active ? 'bg-accent-soft font-medium' : 'hover:bg-sunken')}>
        {busy && <span className="pulse h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-label="Working" />}
        <span className="min-w-0 flex-1 truncate">{session.title}</span>
        <span className="shrink-0 text-[11.5px] text-muted group-focus-within:invisible group-hover:invisible">{relativeTime(session.updated_at)}</span>
      </button>
      <div className="absolute right-3 top-1/2 hidden -translate-y-1/2 gap-0.5 group-focus-within:flex group-hover:flex">
        <button type="button" className="icon-btn !h-6 !w-6 bg-surface" aria-label={`Rename ${session.title}`} title="Rename"
          onClick={() => { setTitle(session.title); setMode('rename') }}><Pencil size={13} /></button>
        <button type="button" className="icon-btn !h-6 !w-6 bg-surface" aria-label={`Delete ${session.title}`} title="Delete"
          onClick={() => setMode('delete')}><Trash2 size={13} /></button>
      </div>
    </li>
  )
}

export function Sidebar() {
  const sessions = useStore((state) => state.found ?? state.sessions)
  const activeId = useStore((state) => state.main.activeId)
  const busy = useStore((state) => state.busy)
  const online = useStore((state) => state.online)
  const offline = useStore((state) => state.offline)
  const version = useStore((state) => state.app?.version)
  const scope = useStore((state) => state.scope)
  const projectName = useStore((state) => (state.project ? state.projects.find((item) => item.path === state.project)?.name ?? state.project.split(/[\\/]/).pop() ?? null : null))
  const [query, setQuery] = useState('')
  const [theme, cycleTheme] = useTheme()
  const timer = useRef(0)

  function search(value: string) {
    setQuery(value)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => void actions.loadSessions(value), 180)
  }

  const ThemeIcon = theme === 'light' ? Sun : theme === 'dark' ? Moon : Monitor
  const themeLabel = theme === 'system' ? 'Theme follows the system' : theme === 'light' ? 'Light theme' : 'Dark theme'

  return (
    <nav aria-label="Chats" className="flex h-full w-[16.5rem] shrink-0 flex-col border-r border-line bg-surface">
      <div className="chrome flex h-11 shrink-0 items-center gap-1 pl-4 pr-2">
        <span className="flex flex-1 items-center gap-1.5 text-[15px] font-semibold tracking-[-0.01em]">
          <svg viewBox="300 268 424 536" className="h-[17px] w-[14px] text-ink-2" aria-hidden>
            <path d="M352 312 H672 V600 a160 160 0 0 1 -320 0 V560" fill="none" stroke="currentColor" strokeWidth="76" strokeLinecap="round" strokeLinejoin="round" />
            <rect x="452" y="452" width="120" height="120" rx="30" fill="currentColor" opacity="0.55" />
          </svg>
          Jarvis
        </span>
        <button type="button" className="icon-btn" onClick={() => actions.newChat()} aria-label="New chat" title="New chat (Ctrl+Shift+O)"><SquarePen size={16} /></button>
        <button type="button" className="icon-btn max-md:hidden" onClick={() => actions.toggleChatList()} aria-label="Hide the chat list" title="Hide the chat list (Ctrl+B)"><PanelLeft size={17} /></button>
      </div>
      <div className="relative shrink-0 px-2 pb-2">
        <Search size={14} className="pointer-events-none absolute left-[18px] top-[10px] text-muted" aria-hidden />
        <input className="field !h-8 !pl-8 !text-[13.5px]" placeholder="Search chats" aria-label="Search chats"
          value={query} onChange={(event) => search(event.target.value)} />
      </div>
      {projectName && (
        <div className="flex shrink-0 gap-1 px-2 pb-2" role="group" aria-label="Which chats to show">
          {(['project', 'all'] as const).map((value) => (
            <button key={value} type="button" aria-pressed={scope === value} onClick={() => actions.setScope(value)}
              className={clsx('min-w-0 truncate rounded-md px-2 py-1 text-[12.5px]', scope === value ? 'bg-sunken font-medium text-ink' : 'text-muted hover:text-ink')}>
              {value === 'project' ? projectName : 'All chats'}
            </button>
          ))}
        </div>
      )}
      <ul className="min-h-0 flex-1 space-y-px overflow-y-auto pb-2">
        {sessions.map((session) => (
          <Row key={session.id} session={session} active={session.id === activeId} busy={Boolean(busy[session.id])} />
        ))}
        {!sessions.length && (
          <li className="px-4 py-3 text-[13.5px] text-muted">{query ? 'No chat matches.' : projectName && scope === 'project' ? 'No chats in this project yet.' : 'Your chats appear here.'}</li>
        )}
      </ul>
      <div className="chrome flex h-11 shrink-0 items-center gap-1 border-t border-line px-2">
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => actions.openSettings('models')} title="Settings (Ctrl+,)">
          <Settings size={14} aria-hidden /> Settings
        </button>
        <button type="button" className="icon-btn" onClick={cycleTheme} aria-label={themeLabel} title={themeLabel}><ThemeIcon size={15} /></button>
        <span className="ml-auto flex items-center gap-1.5 pr-1 text-[12px] text-muted" title={online ? 'Connected to Jarvis' : offline ? 'Not connected' : 'Connecting'}>
          <span className={clsx('h-1.5 w-1.5 rounded-full', online ? 'bg-ok' : offline ? 'bg-danger' : 'bg-line-strong')} aria-hidden />
          {online ? (version ? `v${version}` : 'Connected') : offline ? 'Offline' : 'Connecting'}
        </span>
      </div>
    </nav>
  )
}
