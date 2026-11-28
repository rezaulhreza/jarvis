// The pop-ups of a chat's row in the chat list: its menu (right-click or the "…" button) and the
// list of its pull requests.

import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Archive, ArchiveRestore, Check, ChevronLeft, ChevronRight, FolderInput, GitFork, GitPullRequest, Mail, MailOpen, Pencil, Pin, PinOff, Plus, Trash2 } from 'lucide-react'
import clsx from 'clsx'
import { pullRequestName } from '../lib/format'
import { actions, useStore } from '../lib/store'
import type { Session } from '../lib/types'

export interface Point { x: number; y: number }

const ITEMS = '[role^="menuitem"]'
const EDGE = 8

/** A menu at a point on the screen, kept inside the window. Arrow keys move, Enter picks, Escape closes. */
function Popup({ at, label, onClose, view = '', children }: {
  at: Point; label: string; onClose: (returnFocus: boolean) => void; view?: string; children: React.ReactNode
}) {
  const box = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  useEffect(() => { close.current = onClose })

  useLayoutEffect(() => {
    const element = box.current
    if (!element) return
    element.style.left = `${Math.max(EDGE, Math.min(at.x, window.innerWidth - element.offsetWidth - EDGE))}px`
    element.style.top = `${Math.max(EDGE, Math.min(at.y, window.innerHeight - element.offsetHeight - EDGE))}px`
    element.querySelector<HTMLElement>(`input, ${ITEMS}`)?.focus()
  }, [at, view])

  useEffect(() => {
    const outside = (event: Event) => { if (!box.current?.contains(event.target as Node)) close.current(false) }
    const away = () => close.current(false)
    document.addEventListener('pointerdown', outside, true)
    document.addEventListener('scroll', outside, true)
    window.addEventListener('resize', away)
    window.addEventListener('blur', away)
    return () => {
      document.removeEventListener('pointerdown', outside, true)
      document.removeEventListener('scroll', outside, true)
      window.removeEventListener('resize', away)
      window.removeEventListener('blur', away)
    }
  }, [])

  function onKey(event: React.KeyboardEvent) {
    if (event.key === 'Escape' || event.key === 'Tab') {
      event.preventDefault()
      event.stopPropagation() // Escape closes the menu only; it must not stop a running turn
      close.current(true)
      return
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    const items = Array.from(box.current?.querySelectorAll<HTMLElement>(ITEMS) ?? [])
    const index = items.indexOf(document.activeElement as HTMLElement)
    const next = event.key === 'ArrowDown' ? (index + 1) % items.length : (index <= 0 ? items.length : index) - 1
    items[next]?.focus()
  }

  return createPortal(
    <div ref={box} role="menu" aria-label={label} onKeyDown={onKey} onContextMenu={(event) => event.preventDefault()}
      className="pop chrome fixed z-50 max-h-[calc(100dvh-1rem)] w-60 overflow-y-auto rounded-lg border border-line bg-surface p-1 shadow-pop">
      {children}
    </div>,
    document.body,
  )
}

const ITEM = 'flex w-full items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-[13.5px] hover:bg-sunken focus-visible:bg-sunken'

function Item({ icon, onClick, children, danger = false, checked }: {
  icon: React.ReactNode; onClick: () => void; children: React.ReactNode; danger?: boolean; checked?: boolean
}) {
  return (
    <button type="button" role={checked === undefined ? 'menuitem' : 'menuitemradio'} aria-checked={checked}
      onClick={onClick} className={clsx(ITEM, danger && 'text-danger')}>
      <span className={clsx('flex h-4 w-4 shrink-0 items-center justify-center', !danger && 'text-muted')} aria-hidden>{icon}</span>
      <span className="min-w-0 flex-1 truncate">{children}</span>
    </button>
  )
}

/**
 * The menu of a chat. A side chat belongs to its chat, so it can only be renamed or deleted. A side session (one
 * its chat started) can also be marked as unread.
 */
export function ChatMenu({ session, side, at, onClose, onRename, onDelete }: {
  session: Session; side: boolean; at: Point; onClose: (returnFocus: boolean) => void; onRename: () => void; onDelete: () => void
}) {
  const sections = useStore((state) => state.sections)
  const [view, setView] = useState<'main' | 'move' | 'new'>('main')
  const [name, setName] = useState('')

  /** Do the thing, then close and put the keyboard back on the row. */
  const pick = (run: () => void) => () => { onClose(true); run() }
  const move = (sectionId: string | null) => pick(() => void actions.mark(session.id, { section_id: sectionId }))

  return (
    <Popup at={at} label={`Actions for ${session.title}`} onClose={onClose} view={view}>
      {view === 'main' && (
        <>
          {!side && (
            <Item icon={session.pinned ? <PinOff size={14} /> : <Pin size={14} />}
              onClick={pick(() => void actions.mark(session.id, { pinned: !session.pinned }))}>{session.pinned ? 'Unpin' : 'Pin'}</Item>
          )}
          {(!side || session.parent) && (
            <Item icon={session.unread ? <MailOpen size={14} /> : <Mail size={14} />}
              onClick={pick(() => void actions.mark(session.id, { unread: !session.unread }))}>{session.unread ? 'Mark as read' : 'Mark as unread'}</Item>
          )}
          <Item icon={<Pencil size={14} />} onClick={() => { onClose(false); onRename() }}>Rename</Item>
          {!side && (
            <>
              <Item icon={<GitFork size={14} />} onClick={pick(() => void actions.duplicate(session.id))}>Fork</Item>
              <button type="button" role="menuitem" aria-haspopup="menu" className={ITEM} onClick={() => setView('move')}>
                <FolderInput size={14} className="mx-px shrink-0 text-muted" aria-hidden />
                <span className="flex-1">Move to section</span>
                <ChevronRight size={14} className="shrink-0 text-muted" aria-hidden />
              </button>
              <Item icon={session.archived ? <ArchiveRestore size={14} /> : <Archive size={14} />}
                onClick={pick(() => void actions.mark(session.id, { archived: !session.archived }))}>{session.archived ? 'Unarchive' : 'Archive'}</Item>
            </>
          )}
          <div role="separator" className="my-1 border-t border-line" />
          <Item icon={<Trash2 size={14} />} danger onClick={() => { onClose(false); onDelete() }}>Delete</Item>
        </>
      )}
      {view === 'move' && (
        <>
          <Item icon={<ChevronLeft size={14} />} onClick={() => setView('main')}>Back</Item>
          <div role="separator" className="my-1 border-t border-line" />
          {sections.map((section) => (
            <Item key={section.id} checked={section.id === session.section_id}
              icon={section.id === session.section_id ? <Check size={14} /> : null} onClick={move(section.id)}>{section.name}</Item>
          ))}
          {session.section_id && <Item icon={null} onClick={move(null)}>Remove from section</Item>}
          <Item icon={<Plus size={14} />} onClick={() => setView('new')}>New section</Item>
        </>
      )}
      {view === 'new' && (
        <form className="space-y-2 p-1.5" onSubmit={(event) => {
          event.preventDefault()
          if (name.trim()) pick(() => void actions.createSection(name.trim(), session.id))()
        }}>
          <input className="field !h-8 !text-[13.5px]" placeholder="Section name" aria-label="Section name" maxLength={60}
            value={name} onChange={(event) => setName(event.target.value)}
            onKeyDown={(event) => { if (event.key !== 'Escape' && event.key !== 'Tab') event.stopPropagation() }} />
          <div className="flex justify-end gap-2">
            <button type="button" className="btn btn-sm" onClick={() => setView('move')}>Back</button>
            <button type="submit" className="btn btn-primary btn-sm" disabled={!name.trim()}>Create and move</button>
          </div>
        </form>
      )}
    </Popup>
  )
}

/** The pull requests a chat links to. Each one opens in the browser. */
export function PullRequestList({ urls, at, onClose }: { urls: string[]; at: Point; onClose: (returnFocus: boolean) => void }) {
  return (
    <Popup at={at} label="Pull requests" onClose={onClose}>
      {urls.map((url) => (
        <a key={url} role="menuitem" href={url} target="_blank" rel="noreferrer noopener" className={ITEM} title={url}
          onClick={() => window.setTimeout(() => onClose(false), 0)}>
          <GitPullRequest size={14} className="mx-px shrink-0 text-muted" aria-hidden />
          <span className="min-w-0 flex-1 truncate">{pullRequestName(url)}</span>
        </a>
      ))}
    </Popup>
  )
}
