import { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronRight, Ellipsis, FolderPlus, GitPullRequest, Monitor, Moon, PanelLeft, Plus, Search, Settings, SquarePen, Sun, X } from 'lucide-react'
import clsx from 'clsx'
import { relativeTime, runLabel, shortPath } from '../lib/format'
import { isUnseen, markSeen, useSeen } from '../lib/seen'
import { actions, useStore } from '../lib/store'
import { useTheme } from '../lib/theme'
import type { Project, Section, Session } from '../lib/types'
import { ChatMenu, PullRequestList } from './ChatMenu'
import type { Point } from './ChatMenu'
import { StateDot } from './Sessions'

// The chat list, grouped like a desktop app: pinned chats, the user's own sections, one group per project,
// "This computer" for chats started outside a project, and the archive. A chat's side chat and the sessions
// it started sit under it.

const FOLD_KEY = 'jarvis.folded'
const OPEN_GROUPS = 3 // groups after the most recent few start folded
const FIRST_CHATS = 8 // a long group shows this many chats until the user asks for the rest
const COMPUTER = '' // the group key of chats outside a project
// Project groups are keyed by their folder's path, so these keys cannot clash with one.
const PINNED = 'pinned'
const ARCHIVED = 'archived'

function readFolded(): Record<string, boolean> {
  try { return JSON.parse(localStorage.getItem(FOLD_KEY) ?? '{}') as Record<string, boolean> } catch { return {} }
}

interface Group {
  key: string; name: string; kind: 'pinned' | 'section' | 'project' | 'computer' | 'archived'
  project: Project | null; sessions: Session[]; recent: number
}

/**
 * Put the chats in groups: pinned chats, the user's sections, the projects (most recently used first),
 * "This computer", then the archive. A chat is in one group only.
 * "This computer" holds the chats started without a project, in the folder Jarvis itself runs in.
 */
function groupsOf(sessions: Session[], projects: Project[], sections: Section[], searching: boolean, home: string | null): Group[] {
  const byPath = new Map(projects.filter((project) => project.path !== home).map((project) => [project.path, project]))
  const groups = new Map<string, Group>()
  const group = (key: string, kind: Group['kind'], name: string, project: Project | null = null): Group => {
    let found = groups.get(key)
    if (!found) {
      found = { key, kind, name, project, sessions: [], recent: project?.last_used ?? 0 }
      groups.set(key, found)
    }
    return found
  }
  const projectGroup = (path: string) => group(path, 'project', byPath.get(path)?.name ?? path, byPath.get(path))
  const sectionGroup = (section: Section) => group(`section:${section.id}`, 'section', section.name)
  if (!searching) {
    for (const path of byPath.keys()) projectGroup(path) // a project with no chats yet still shows
    for (const section of sections) sectionGroup(section) // and so does an empty section
  }
  for (const session of sessions) {
    const section = sections.find((item) => item.id === session.section_id)
    const target = session.archived ? group(ARCHIVED, 'archived', 'Archived')
      : session.pinned ? group(PINNED, 'pinned', 'Pinned')
        : section ? sectionGroup(section)
          : session.cwd && byPath.has(session.cwd) ? projectGroup(session.cwd)
            : group(COMPUTER, 'computer', 'This computer')
    target.sessions.push(session)
    target.recent = Math.max(target.recent, session.updated_at)
  }
  const all = [...groups.values()]
  const of = (kind: Group['kind']) => all.filter((item) => item.kind === kind)
  const inOrder = sections.map((section) => groups.get(`section:${section.id}`)).filter((item) => item !== undefined)
  return [...of('pinned'), ...inOrder, ...of('project').sort((a, b) => b.recent - a.recent), ...of('computer'), ...of('archived')]
}

/** The dot at the end of a row: quiet while Jarvis works, clear when there is something to read. */
function Dot({ busy, unseen, unread }: { busy: boolean; unseen: boolean; unread: boolean }) {
  if (busy) return <span className="pulse h-1.5 w-1.5 shrink-0 rounded-full bg-muted" role="img" aria-label="Working" />
  if (unread || unseen) return <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent" role="img" aria-label={unread ? 'Unread' : 'New'} />
  return null
}

function Row({ session, active, busy, unseen, side, depth = 0 }: {
  session: Session; active: boolean; busy: boolean; unseen: boolean; side?: React.ReactNode; depth?: number
}) {
  const [childrenOpen, setChildrenOpen] = useState(true)
  const [mode, setMode] = useState<'view' | 'rename' | 'delete'>('view')
  const [popup, setPopup] = useState<{ kind: 'menu' | 'pulls'; at: Point } | null>(null)
  const [title, setTitle] = useState(session.title)
  const field = useRef<HTMLInputElement>(null)
  const main = useRef<HTMLButtonElement>(null)
  const unread = Boolean(session.unread)
  const pulls = session.pull_requests ?? []

  useEffect(() => { if (mode === 'rename') field.current?.select() }, [mode])

  function saveTitle() {
    const next = title.trim()
    if (next && next !== session.title) void actions.rename(session.id, next)
    setMode('view')
  }

  function closePopup(returnFocus: boolean) {
    setPopup(null)
    if (returnFocus) main.current?.focus()
  }

  /** Open a pop-up under the button that asked for it. */
  function popUnder(kind: 'menu' | 'pulls', button: HTMLElement) {
    const box = button.getBoundingClientRect()
    setPopup({ kind, at: { x: box.left, y: box.bottom + 4 } })
  }

  if (mode === 'rename') {
    return (
      <li className="px-2 py-0.5" style={{ paddingLeft: 8 + depth * 16 }}>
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
    <li>
      <div className="px-2" style={{ paddingLeft: 8 + depth * 16 }}
        onContextMenu={(event) => {
          event.preventDefault()
          // The menu key sends no pointer position, so the menu goes under the row.
          if (event.clientX || event.clientY) setPopup({ kind: 'menu', at: { x: event.clientX, y: event.clientY } })
          else popUnder('menu', event.currentTarget)
        }}>
        <div className={clsx('group flex items-center gap-1 rounded-md pr-1.5',
          active ? 'bg-accent-soft' : popup ? 'bg-sunken' : 'hover:bg-sunken')}>
          <button ref={main} type="button" onClick={() => {
            if (unread) void actions.mark(session.id, { unread: false })
            void (depth ? actions.openSide(session.id) : actions.open(session.id))
          }} aria-current={active ? 'page' : undefined}
            className={clsx('min-w-0 flex-1 truncate rounded-md py-1.5 pl-2.5 text-left text-[13.5px]',
              active && 'font-medium', depth > 0 && !active && 'text-ink-2', unread && 'font-semibold')}>
            {session.title}
          </button>
          {pulls.length > 0 && (
            <button type="button" className="flex shrink-0 items-center gap-0.5 rounded px-1 py-0.5 text-[11.5px] text-muted hover:bg-surface hover:text-ink"
              aria-haspopup="menu" aria-expanded={popup?.kind === 'pulls'} title="Pull requests"
              aria-label={`${pulls.length} pull ${pulls.length === 1 ? 'request' : 'requests'} in ${session.title}`}
              onClick={(event) => popUnder('pulls', event.currentTarget)}>
              <GitPullRequest size={12} aria-hidden /> {pulls.length}
            </button>
          )}
          <span className={clsx('flex shrink-0 items-center pr-0.5', !(session.run || busy || unseen || unread) && 'group-focus-within:hidden group-hover:hidden max-md:hidden', popup && '!hidden')}>
            {session.run ? <span title={runLabel(session.run)} className="flex items-center"><StateDot run={session.run} /></span>
              : busy || unseen || unread ? <Dot busy={busy} unseen={unseen} unread={unread} />
              : <span className="text-[11.5px] text-muted">{relativeTime(session.updated_at)}</span>}
          </span>
          <span className={clsx('shrink-0 gap-0.5 group-focus-within:flex group-hover:flex max-md:flex', popup ? 'flex' : 'hidden')}>
            {side && (
              <button type="button" className="icon-btn !h-6 !w-6" aria-expanded={childrenOpen}
                aria-label={childrenOpen ? 'Hide the chats under this one' : 'Show the chats under this one'} onClick={() => setChildrenOpen(!childrenOpen)}>
                {childrenOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              </button>
            )}
            <button type="button" className="icon-btn !h-6 !w-6" aria-haspopup="menu" aria-expanded={popup?.kind === 'menu'}
              aria-label={`Actions for ${session.title}`} title="More" onClick={(event) => popUnder('menu', event.currentTarget)}>
              <Ellipsis size={14} />
            </button>
          </span>
        </div>
      </div>
      {popup?.kind === 'menu' && (
        <ChatMenu session={session} side={depth > 0} at={popup.at} onClose={closePopup}
          onRename={() => { setTitle(session.title); setMode('rename') }} onDelete={() => setMode('delete')} />
      )}
      {popup?.kind === 'pulls' && <PullRequestList urls={pulls} at={popup.at} onClose={closePopup} />}
      {side && childrenOpen && <ul>{side}</ul>}
    </li>
  )
}

/** A session this chat started, from the known rows. A text key keeps the selector stable. */
function ChildRow({ id, sideActive, busy }: { id: string; sideActive: string | null | undefined; busy: Record<string, boolean> }) {
  const child = useStore((state) => state.known[id])
  if (!child) return null
  return <Row session={child} depth={1} active={child.id === sideActive} busy={Boolean(busy[child.id])}
    unseen={child.id !== sideActive && !busy[child.id] && isUnseen(child.id, child.updated_at)} />
}

/** A chat and, under it, its side chat and the sessions it started. */
function ChatItem({ session }: { session: Session }) {
  const sideId = session.side ?? null
  const children = session.children ?? []
  const childKey = children.join(' ')
  const side = useStore((state) => (sideId ? state.known[sideId] : undefined))
  const mainId = useStore((state) => state.main.activeId)
  const sideActive = useStore((state) => state.side?.activeId)
  const busy = useStore((state) => state.busy)
  useSeen()
  useEffect(() => { if (sideId) void actions.loadSide(sideId) }, [sideId])
  useEffect(() => { for (const id of childKey.split(' ').filter(Boolean)) void actions.loadSide(id) }, [childKey])
  const sideRow = side || children.length ? (
    <>
      {side && <Row key={side.id} session={side} depth={1} active={side.id === sideActive} busy={Boolean(busy[side.id])}
        unseen={side.id !== sideActive && !busy[side.id] && isUnseen(side.id, side.updated_at)} />}
      {children.map((id) => <ChildRow key={id} id={id} sideActive={sideActive} busy={busy} />)}
    </>
  ) : undefined
  return (
    <Row session={session} active={session.id === mainId} busy={Boolean(busy[session.id])} side={sideRow}
      unseen={session.id !== mainId && !busy[session.id] && isUnseen(session.id, session.updated_at)} />
  )
}

/** The chats of one group: the first few, and the rest on request. The open chat always shows. */
function GroupChats({ group }: { group: Group }) {
  const [all, setAll] = useState(false)
  const activeId = useStore((state) => state.main.activeId)
  const shown = all ? group.sessions : group.sessions.filter((session, index) => index < FIRST_CHATS || session.id === activeId)
  const hidden = group.sessions.length - shown.length
  return (
    <ul className="space-y-px pt-0.5">
      {shown.map((session) => <ChatItem key={session.id} session={session} />)}
      {!group.sessions.length && <li className="px-4 py-1 text-[12.5px] text-muted">No chats yet.</li>}
      {hidden > 0 && (
        <li className="px-2">
          <button type="button" className="w-full rounded-md py-1 pl-2.5 text-left text-[12.5px] text-muted hover:bg-sunken hover:text-ink" onClick={() => setAll(true)}>
            Show {hidden} more
          </button>
        </li>
      )}
    </ul>
  )
}

function GroupHeading({ group, open, onToggle }: { group: Group; open: boolean; onToggle: () => void }) {
  const missing = group.project ? !group.project.exists : false
  const hint = group.project ? shortPath(group.project.path) : group.kind === 'computer' ? 'Chats outside a project' : undefined
  const quiet = 'icon-btn !h-6 !w-6 opacity-0 focus-visible:opacity-100 group-hover/heading:opacity-100 max-md:opacity-100'
  return (
    <div className="group/heading flex items-center gap-1 pl-4 pr-2 pt-3">
      <button type="button" aria-expanded={open} onClick={onToggle} title={hint}
        className="flex min-w-0 items-center gap-1 rounded py-0.5 text-[12.5px] font-medium text-muted hover:text-ink">
        <span className="truncate">{group.name}</span>
        {open ? <ChevronDown size={13} className="shrink-0" aria-hidden /> : <ChevronRight size={13} className="shrink-0" aria-hidden />}
      </button>
      {missing && <span className="shrink-0 text-[11.5px] text-warn">Folder not found</span>}
      <span className="flex-1" />
      {group.kind === 'section' && (
        <button type="button" className={quiet} aria-label={`Remove the section ${group.name}`} title="Remove the section. Its chats stay."
          onClick={() => void actions.deleteSection(group.key.slice('section:'.length))}><X size={13} /></button>
      )}
      {missing && group.project && (
        <button type="button" className="icon-btn !h-6 !w-6" aria-label={`Remove ${group.name} from the list`} title="Remove from the list"
          onClick={() => void actions.removeProject(group.project!.path)}><X size={13} /></button>
      )}
      {!missing && (group.kind === 'project' || group.kind === 'computer') && (
        <button type="button" className={quiet} aria-label={`New chat in ${group.name}`} title={`New chat in ${group.name}`}
          onClick={() => actions.startChatIn(group.project?.path ?? null)}><Plus size={14} /></button>
      )}
    </div>
  )
}

export function Sidebar() {
  const sessions = useStore((state) => state.found ?? state.sessions)
  const searching = useStore((state) => state.found !== null)
  const projects = useStore((state) => state.projects)
  const sections = useStore((state) => state.sections)
  const activeId = useStore((state) => state.main.activeId)
  const activeCwd = useStore((state) => (state.main.activeId ? state.known[state.main.activeId]?.cwd ?? null : null))
  const online = useStore((state) => state.online)
  const offline = useStore((state) => state.offline)
  const version = useStore((state) => state.app?.version)
  const home = useStore((state) => state.app?.cwd ?? null)
  const [query, setQuery] = useState('')
  const [folded, setFolded] = useState(readFolded)
  const [theme, cycleTheme] = useTheme()
  const timer = useRef(0)

  // What is open now counts as seen.
  // A text key, not a new array: a selector must return the same value while nothing changed.
  const shownKey = useStore((state) => [state.main.activeId, state.side?.activeId]
    .map((id) => (id && state.known[id] ? `${id}@${state.known[id].updated_at}` : '')).join(' '))
  useEffect(() => {
    for (const part of shownKey.split(' ')) {
      const [id, at] = part.split('@')
      if (id && at) markSeen(id, Number(at))
    }
  }, [shownKey])

  function search(value: string) {
    setQuery(value)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => void actions.loadSessions(value), 180)
  }

  function toggle(key: string, open: boolean) {
    const next = { ...folded, [key]: open }
    setFolded(next)
    try { localStorage.setItem(FOLD_KEY, JSON.stringify(next)) } catch { /* storage is blocked */ }
  }

  const groups = groupsOf(sessions, projects, sections, searching, home)
  const projectIndex = (group: Group) => groups.filter((item) => item.kind === 'project').indexOf(group)
  // Open: what the user chose. Else the archive starts folded; pinned chats, sections, "This computer",
  // the group of the open chat and the most recent few projects start open.
  const openAtFirst = (group: Group) => group.kind === 'archived' ? group.sessions.some((item) => item.id === activeId)
    : group.kind !== 'project' || (activeCwd !== null && group.key === activeCwd) || projectIndex(group) < OPEN_GROUPS
  const isOpen = (group: Group) => searching || (group.key in folded ? !folded[group.key] : openAtFirst(group))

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
        <button type="button" className="icon-btn" onClick={() => actions.startChatIn(null)} aria-label="New chat" title="New chat (Ctrl+Shift+O)"><SquarePen size={16} /></button>
        <button type="button" className="icon-btn max-md:hidden" onClick={() => actions.toggleChatList()} aria-label="Hide the chat list" title="Hide the chat list (Ctrl+B)"><PanelLeft size={17} /></button>
      </div>
      <div className="relative shrink-0 px-2">
        <Search size={14} className="pointer-events-none absolute left-[18px] top-[10px] text-muted" aria-hidden />
        <input className="field !h-8 !pl-8 !text-[13.5px]" placeholder="Search chats" aria-label="Search chats"
          value={query} onChange={(event) => search(event.target.value)} />
      </div>
      <div className="shrink-0 px-2 pt-1">
        <button type="button" onClick={() => void actions.chooseFolder()}
          className="flex w-full items-center gap-2 rounded-md py-1.5 pl-2.5 pr-2 text-left text-[13.5px] text-ink-2 hover:bg-sunken">
          <FolderPlus size={15} className="text-muted" aria-hidden /> Open project
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto pb-2">
        {groups.map((group) => {
          const open = isOpen(group)
          return (
            <section key={group.key || 'computer'} aria-label={group.name}>
              <GroupHeading group={group} open={open} onToggle={() => toggle(group.key, open)} />
              {open && <GroupChats group={group} />}
            </section>
          )
        })}
        {!groups.length && (
          <p className="px-4 py-3 text-[13.5px] text-muted">{query ? 'No chat matches.' : 'Your chats appear here.'}</p>
        )}
      </div>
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
