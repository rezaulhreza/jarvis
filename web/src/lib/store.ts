// The app's state in one place. Stream events are applied as they arrive and the
// UI is told at most once per frame, so a fast stream does not re-render per token.
//
// There are two panes: the main chat and an optional side chat beside it. Each
// pane follows one session, and turns in several sessions can run at once.

import { createContext, useContext, useSyncExternalStore } from 'react'
import { api, ApiError } from './api'
import { learnModelName } from './format'
import { Socket } from './socket'
import { applyEvent, emptyTurn, entriesFromMessages } from './turn'
import type { AppState, AssistantEntry, Block, ChatMarks, Context, Entry, Limits, LimitWindow, MessageOrigin, Project, QueueItem, Section, ServerEvent, Session, Todo, Workflow } from './types'

export interface Toast { id: number; text: string; level: 'info' | 'error' }
export type SettingsTab = 'models' | 'routing' | 'voice' | 'web' | 'computer' | 'connectors' | 'skills' | 'workflows' | 'knowledge' | 'memory' | 'usage'
export type PaneId = 'main' | 'side'
/** The panes on the right: the project's files, a browser for pages on this machine, a terminal. */
export type ToolPane = 'files' | 'browser' | 'terminal' | 'info' | 'artifacts'

export interface Pane {
  activeId: string | null
  entries: Entry[]
  loading: boolean
  context: Context | null
  route: { provider: string | null; model: string | null }
  queue: QueueItem[]
  todos: Todo[]
  forkOf?: string | null // a side chat that is not made yet: the chat it copies when the first message is sent
}

export interface State {
  app: AppState | null
  loadError: string | null
  online: boolean
  offline: boolean // show the offline state: a connection failed, or none came in time
  limits: Record<string, Limits> // the last usage limits each subscription reported
  workflows: Workflow[]
  sessions: Session[] // every chat, newest first
  found: Session[] | null // the chats that match the search, while there is one
  sections: Section[] // the user's sections of the chat list, oldest first
  known: Record<string, Session> // every chat seen, by id: side chats and chats outside the list too
  projects: Project[] // folders opened as projects, most recent first
  project: string | null // the open project's folder: new chats start there
  folderPicker: boolean // the folder browser is open
  query: string
  main: Pane
  side: Pane | null
  busy: Record<string, boolean>
  effort: string | null
  mode: string
  toast: Toast | null
  settings: SettingsTab | null
  modelPicker: PaneId | null
  sidebar: boolean // the chat list as a drawer, on a narrow window
  sidebarHidden: boolean // the chat list collapsed, on a wide window
  tools: ToolPane[] // the right-hand panes that are open, in the order they were opened
  tool: ToolPane | null // the one in front
  filePath: string | null // the file open in the Files pane
}

function readFlag(key: string): boolean {
  try { return localStorage.getItem(key) === '1' } catch { return false }
}

function readText(key: string): string | null {
  try { return localStorage.getItem(key) } catch { return null }
}

function writeText(key: string, value: string | null): void {
  try {
    if (value === null) localStorage.removeItem(key)
    else localStorage.setItem(key, value)
  } catch { /* storage is blocked */ }
}

const emptyPane = (): Pane => ({ activeId: null, entries: [], loading: false, context: null, route: { provider: null, model: null }, queue: [], todos: [] })

const initial: State = {
  app: null, loadError: null, online: false, offline: false, limits: {}, workflows: [], sessions: [], found: null, sections: [], known: {}, projects: [], project: readText('jarvis.project'), folderPicker: false, query: '', main: emptyPane(), side: null,
  busy: {}, effort: null, mode: 'auto', toast: null, settings: null, modelPicker: null, sidebar: false,
  sidebarHidden: readFlag('jarvis.sidebarHidden'), tools: [], tool: null, filePath: null,
}

type TurnListener = (event: ServerEvent) => void

let state = initial
const listeners = new Set<() => void>()
const turnListeners = new Set<TurnListener>()
const pendingRequest: Record<PaneId, string | null> = { main: null, side: null }
const replayTimer: Record<PaneId, number> = { main: 0, side: 0 }
let frame = 0
let toastTimer = 0
let wasOffline = false
let sequence = 0
let started = false

function notify(): void {
  frame = 0
  for (const listener of listeners) listener()
}

function set(patch: Partial<State>): void {
  state = { ...state, ...patch }
  if (frame) return
  // A hidden tab gets no animation frames, and a hands-free voice chat still needs updates.
  frame = document.hidden ? window.setTimeout(notify, 80) : requestAnimationFrame(notify)
}

function setPane(id: PaneId, patch: Partial<Pane>): void {
  const current = state[id]
  if (current) set({ [id]: { ...current, ...patch } } as Partial<State>)
}

export function useStore<T>(select: (state: State) => T): T {
  return useSyncExternalStore(
    (listener) => { listeners.add(listener); return () => listeners.delete(listener) },
    () => select(state),
  )
}

export const PaneContext = createContext<PaneId>('main')
export const usePaneId = () => useContext(PaneContext)
const EMPTY = emptyPane()

/** Read from the pane this component is in. */
export function usePane<T>(select: (pane: Pane, state: State) => T): T {
  const id = usePaneId()
  return useStore((current) => select(current[id] ?? EMPTY, current))
}

export const getState = () => state

/** Hear the events of the main chat's turn as they arrive (used by voice). */
export function onTurnEvent(listener: TurnListener): () => void {
  turnListeners.add(listener)
  return () => turnListeners.delete(listener)
}

export function toast(text: string, level: Toast['level'] = 'info'): void {
  window.clearTimeout(toastTimer)
  const item = { id: ++sequence, text, level }
  set({ toast: item })
  toastTimer = window.setTimeout(() => { if (state.toast?.id === item.id) set({ toast: null }) }, level === 'error' ? 7000 : 3500)
}

export function fail(error: unknown): void {
  const message = error instanceof ApiError ? [error.message, error.hint].filter(Boolean).join(' ') : String(error)
  toast(message, 'error')
}

// --- entries -------------------------------------------------------------------

function liveIndex(entries: Entry[]): number {
  const last = entries[entries.length - 1]
  return last && last.role === 'assistant' && last.status === 'running' ? entries.length - 1 : -1
}

/** True while the pane's chat has a turn in progress. */
export function paneBusy(pane: Pane | null, current: State): boolean {
  if (!pane) return false
  return pane.activeId ? Boolean(current.busy[pane.activeId]) : liveIndex(pane.entries) !== -1
}

function applyToPane(id: PaneId, event: ServerEvent): void {
  const pane = state[id]
  if (!pane) return
  let entries = pane.entries
  if (event.type === 'turn.start') {
    // A replay of a running turn starts here. Rebuild from the message that started the turn,
    // so parts that were already saved (before a steering message) are not shown twice.
    const at = entries.findIndex((entry) => entry.key === `m${event.message_id}`)
    if (at !== -1) entries = entries.slice(0, at + 1)
    else if (event.origin && Array.isArray(event.content)) {
      // Jarvis started this turn with its own message, such as a report from a session this chat started.
      entries = [...entries, { role: 'user', key: `m${event.message_id}`, content: event.content as Block[], origin: event.origin as MessageOrigin,
        messageId: event.message_id as number }]
    } else {
      // The message just sent learns its stored id, so it can be edited later.
      const last = entries[entries.length - 1]
      const user = last?.role === 'user' ? last : entries[entries.length - 2]
      if (user?.role === 'user' && user.messageId === undefined && typeof event.message_id === 'number') {
        entries = entries.map((entry) => (entry === user ? { ...user, messageId: event.message_id as number } : entry))
      }
    }
  }
  if (event.type === 'turn.steer') {
    // A message the user sent during the turn: the answer so far ends, the message follows, the turn goes on.
    const live = liveIndex(entries)
    const closed = entries.slice()
    const running = live !== -1 ? entries[live] as AssistantEntry : null
    if (live !== -1) {
      const current = closed[live] as AssistantEntry
      if (current.items.length) closed[live] = applyEvent(current, { type: 'turn.end', reason: 'end' })
      else closed.splice(live, 1)
    }
    // A goal that is not met yet steers the turn too. It is Jarvis's own message, not one from the queue.
    // A report from a session the chat started steers it the same way.
    const origin: MessageOrigin = event.origin === 'goal' || event.origin === 'session' ? event.origin : 'user'
    const steering = origin !== 'user' ? -1 : pane.queue.findIndex((item) => item.steering)
    setPane(id, {
      entries: [...closed, { role: 'user', key: `m${event.message_id}`, content: event.content as Block[], origin },
        // The turn goes on with the same model; no new turn.start comes to say so.
        { ...emptyTurn(`live${++sequence}`), provider: running?.provider, model: running?.model, modelName: running?.modelName }],
      queue: steering === -1 ? pane.queue : pane.queue.filter((_, position) => position !== steering),
    })
    return
  }
  let index = liveIndex(entries)
  if (index === -1 && event.type === 'memory') {
    // The memory review runs after the answer; its changes join the answer that just ended.
    index = entries.map((entry) => entry.role).lastIndexOf('assistant')
    if (index === -1) return
  } else if (index === -1) {
    if (event.type !== 'turn.start') return // a late event of a turn this view no longer follows
    entries = [...entries, emptyTurn(`live${++sequence}`)]
    index = entries.length - 1
  }
  const current = entries[index] as AssistantEntry
  const next = applyEvent(current, event)
  if (next === current && entries === pane.entries) return
  const copy = entries.slice()
  copy[index] = next
  const patch: Partial<Pane> = { entries: copy }
  if (event.type === 'turn.start' || event.type === 'turn.route') {
    patch.route = { provider: event.provider as string, model: event.model as string }
    learnModelName(event.provider as string, event.model as string, event.model_name as string | undefined)
  }
  if ((event.type === 'usage' || event.type === 'turn.end') && (event.context as Context | undefined)?.used) {
    patch.context = event.context as Context
  }
  setPane(id, patch)
  if (event.type === 'tool.result' && !event.is_error && pane.activeId) {
    // A new artifact opens in the Artifacts pane (lib/artifacts.ts listens), as it is made, not when a chat loads.
    const made = next.items.find((item) => item.kind === 'tool' && item.id === event.id && item.name === 'artifact')
    if (made) window.dispatchEvent(new CustomEvent('jarvis:artifact', { detail: { sessionId: pane.activeId, tool: made } }))
  }
}

/**
 * Add or replace a chat. Side chats and started sessions are not in the list: the sidebar shows them under their chat,
 * from `known`. Search results only get an update.
 */
function upsertSession(session: Session): void {
  set({ known: { ...state.known, [session.id]: session } })
  if (!session.side_of && !session.parent) {
    const others = state.sessions.filter((item) => item.id !== session.id)
    set({ sessions: [session, ...others].sort((a, b) => b.updated_at - a.updated_at) })
  }
  patchSession(session.id, session)
}

/** Change a chat everywhere it is shown. */
function patchSession(id: string, patch: Partial<Session>): void {
  const change = (list: Session[]) => list.map((item) => (item.id === id ? { ...item, ...patch } : item))
  const known = state.known[id]
  set({ sessions: change(state.sessions), found: state.found && change(state.found),
    ...(known ? { known: { ...state.known, [id]: { ...known, ...patch } } } : {}) })
}

function rememberSessions(list: Session[]): void {
  const known = { ...state.known }
  for (const session of list) known[session.id] = session
  set({ known })
}

/** Show a line from Jarvis at the end of the transcript, under the last answer. `undone`: its file changes were put back. */
function addNotice(paneId: PaneId, level: string, text: string, undone = false): void {
  const pane = state[paneId]
  if (!pane) return
  const notice = { kind: 'notice' as const, id: `n${++sequence}`, level, text }
  const entries = pane.entries.slice()
  const last = entries[entries.length - 1]
  if (last?.role === 'assistant' && last.status !== 'running') {
    entries[entries.length - 1] = { ...last, items: [...last.items, notice], checkpoint: undone ? false : last.checkpoint }
  } else {
    entries.push({ role: 'assistant', key: `notice${sequence}`, items: [notice], status: 'end' })
  }
  setPane(paneId, { entries })
}

// The message box of each pane takes a message back to edit (after a rewind).
const draftTargets: Record<PaneId, ((text: string, attachments: Block[]) => void) | null> = { main: null, side: null }
export function setDraftTarget(paneId: PaneId, target: ((text: string, attachments: Block[]) => void) | null): void {
  draftTargets[paneId] = target
}

const paneIds = (): PaneId[] => (state.side ? ['main', 'side'] : ['main'])

function handle(event: ServerEvent): void {
  const sessionId = event.session_id
  if (event.type === 'session') {
    const session = event.session as Session
    learnModelName(session.provider, session.model, session.model_name)
    for (const id of paneIds()) {
      if (event.request_id && event.request_id === pendingRequest[id]) {
        pendingRequest[id] = null
        if (id === 'main') sessionStorage.setItem('jarvis.session', session.id) // a reload comes back to this chat
        setPane(id, { activeId: session.id })
      }
    }
    const wasBusy = Boolean(state.busy[session.id])
    const before = state.known[session.id]?.run
    upsertSession(session)
    if (session.parent && (before === 'running' || before === 'waiting') && session.run && session.run !== 'running' && session.run !== 'waiting'
      && !paneIds().some((id) => state[id]?.activeId === session.parent || state[id]?.activeId === session.id)) {
      // A session finished while neither it nor its chat is open: its report waits in the chat.
      toast(`The session "${session.title}" ${session.run === 'done' ? 'finished' : session.run === 'stopped' ? 'was stopped' : 'failed'}. Its report is in its chat.`)
    }
    if (!session.busy && wasBusy && !paneIds().some((id) => state[id]?.activeId === session.id)) {
      // A turn ended in a chat that no pane follows: its row stops showing "running".
      const busy = { ...state.busy }
      delete busy[session.id]
      set({ busy })
    }
    if (session.busy && !wasBusy) {
      // Jarvis started a turn in this chat itself (a session's report came back): follow it where it is shown.
      set({ busy: { ...state.busy, [session.id]: true } })
      for (const id of paneIds()) {
        const pane = state[id] as Pane
        if (pane.activeId === session.id && liveIndex(pane.entries) === -1) void actions.open(session.id, true, id)
      }
    }
    return
  }
  if (event.type === 'steer.result') {
    if (event.accepted) return
    // This provider runs its own loop and cannot be steered: the message waits for the turn to end.
    for (const id of paneIds()) {
      const pane = state[id] as Pane
      if (pane.queue.some((item) => `s${item.id}` === event.request_id)) {
        setPane(id, { queue: pane.queue.map((item) => (`s${item.id}` === event.request_id ? { ...item, steering: false } : item)) })
        if (!paneBusy(state[id], state)) actions.sendQueued(id) // the turn ended while the answer was on its way
      }
    }
    return
  }
  if (event.type === 'error') {
    const message = String(event.message ?? 'The server refused the request.')
    // A new chat that could not be made (its folder is gone): the pane stops waiting for it.
    for (const id of paneIds()) if (event.request_id && event.request_id === pendingRequest[id]) pendingRequest[id] = null
    let shown = false
    for (const id of paneIds()) {
      const pane = state[id] as Pane
      const index = liveIndex(pane.entries)
      if (index !== -1 && (!sessionId || sessionId === pane.activeId)) {
        const copy = pane.entries.slice()
        copy[index] = { ...(copy[index] as AssistantEntry), status: 'error', error: { kind: 'unknown', message } }
        setPane(id, { entries: copy })
        shown = true
        break
      }
    }
    if (!shown) toast(message, 'error')
    return
  }
  if (event.type === 'limits') {
    const provider = event.provider as string
    set({ limits: { ...state.limits, [provider]: { ...state.limits[provider], provider, windows: (event.windows as LimitWindow[]) ?? [],
      plan: (event.plan as string | null) ?? state.limits[provider]?.plan, at: Date.now() / 1000 } } })
    return
  }
  if (!sessionId) return
  if (event.type === 'turn.start') set({ busy: { ...state.busy, [sessionId]: true } })
  if (event.type === 'session.title') {
    patchSession(sessionId, { title: event.title as string })
  }
  if (event.type === 'goal') {
    // The goal was met (or changed) during a turn.
    patchSession(sessionId, { goal: (event.goal as string | null) ?? null })
    if (event.met) toast(`Goal met. ${String(event.reason ?? '')}`.trim())
  }
  if (event.type === 'turn.end') {
    const busy = { ...state.busy }
    delete busy[sessionId]
    set({ busy })
    void actions.loadSessions(state.query)
  }
  for (const id of paneIds()) {
    const pane = state[id] as Pane
    if (pane.activeId !== sessionId) continue
    if (event.type === 'turn.start') window.clearTimeout(replayTimer[id])
    if (event.type === 'todos') setPane(id, { todos: (event.items as Todo[]) ?? [] })
    applyToPane(id, event)
    if (id === 'main') for (const listener of turnListeners) listener(event)
    if (event.type === 'turn.end') {
      // Steering messages the turn did not take become ordinary queued messages.
      const after = state[id] as Pane
      if (after.queue.some((item) => item.steering)) setPane(id, { queue: after.queue.map((item) => ({ ...item, steering: false })) })
      if (event.reason === 'end') actions.sendQueued(id)
    }
  }
}

const socket = new Socket(handle, (online) => {
  // A failed or lost connection shows as offline at once; a first connection that is only slow does not.
  set({ online, offline: !online })
  if (!online) {
    wasOffline = true
    return
  }
  if (wasOffline) {
    wasOffline = false
    void actions.refresh()
    void actions.loadSections()
    void actions.loadSessions(state.query)
    for (const id of paneIds()) {
      const activeId = (state[id] as Pane).activeId
      if (activeId) void actions.open(activeId, true, id)
    }
  }
})

function routeFor(session: Session | null, app: AppState | null): Pane['route'] {
  if (session?.provider) return { provider: session.provider, model: session.model }
  return { provider: app?.chat.provider ?? null, model: app?.chat.model ?? null }
}

// --- actions -------------------------------------------------------------------

export const actions = {
  async init(): Promise<void> {
    if (started) return // React runs effects twice in development; one connection is enough
    started = true
    socket.connect()
    window.setTimeout(() => { if (!state.online) set({ offline: true }) }, 1500)
    void actions.loadLimits()
    void actions.loadWorkflows()
    void actions.loadProjects()
    void actions.loadSections()
    await Promise.all([actions.refresh(), actions.loadSessions('')])
    const saved = sessionStorage.getItem('jarvis.session')
    if (saved && state.sessions.some((item) => item.id === saved)) void actions.open(saved)
  },

  async loadWorkflows(): Promise<void> {
    try {
      set({ workflows: (await api.workflows()).workflows })
    } catch { /* workflows are optional; the slash menu still has the built-in commands */ }
  },

  /** Set or clear the goal of a pane's chat. A goal keeps Jarvis working until the condition is true. */
  async setGoal(goal: string | null, paneId: PaneId = 'main'): Promise<void> {
    try {
      let id = state[paneId]?.activeId ?? null
      if (!id) {
        if (!goal) return
        const created = await api.createSession(state.project) // a goal belongs to a chat, so an empty pane gets one first
        upsertSession(created)
        id = created.id
        if (paneId === 'main') sessionStorage.setItem('jarvis.session', id)
        setPane(paneId, { activeId: id })
      }
      const session = await api.setGoal(id, goal)
      upsertSession(session)
      if (goal && !paneBusy(state[paneId], state)) actions.send([{ type: 'text', text: `Work until this is true: ${goal}` }], paneId)
    } catch (error) { fail(error) }
  },

  async loadLimits(): Promise<void> {
    try {
      const { limits } = await api.usage()
      set({ limits: Object.fromEntries(limits.map((item) => [item.provider, item])) })
    } catch { /* usage is extra information; the app works without it */ }
  },

  async refresh(): Promise<void> {
    try {
      const app = await api.state()
      set({ app, loadError: null, effort: app.chat.effort, mode: app.chat.permission_mode })
      // A new chat shows the saved defaults: provider, model, effort and permission mode.
      if (!state.main.activeId && liveIndex(state.main.entries) === -1) setPane('main', { route: routeFor(null, app) })
    } catch (error) {
      set({ loadError: error instanceof ApiError ? error.message : String(error) })
    }
  },

  async loadSessions(query: string): Promise<void> {
    set(query ? { query } : { query, found: null })
    try {
      const { sessions } = await api.sessions(query)
      if (state.query !== query) return // a newer search is on its way
      rememberSessions(sessions)
      const busy = { ...state.busy }
      for (const session of sessions) {
        if (session.busy) busy[session.id] = true
        else delete busy[session.id]
      }
      set(query ? { found: sessions, busy } : { sessions, busy })
    } catch { /* the offline banner already says why */ }
  },

  /** Show a chat in a pane. A turn that runs in the chat shown before keeps running. */
  async open(id: string, quiet = false, paneId: PaneId = 'main'): Promise<void> {
    if (!state[paneId]) return
    window.clearTimeout(replayTimer[paneId])
    pendingRequest[paneId] = null
    if (paneId === 'main') sessionStorage.setItem('jarvis.session', id)
    if (!quiet) {
      setPane(paneId, { activeId: id, entries: [], loading: true, queue: [], context: null, todos: [] })
      if (paneId === 'main') set({ sidebar: false })
    }
    try {
      const { session, messages } = await api.session(id)
      if (state[paneId]?.activeId !== id) return
      set({ known: { ...state.known, [session.id]: session } }) // the pane's header reads its title from here
      if (!quiet && session.unread) void actions.mark(id, { unread: false }) // opening a chat reads it
      setPane(paneId, { entries: entriesFromMessages(messages), loading: false, context: session.context, route: routeFor(session, state.app), todos: session.todos ?? [] })
      if (session.busy) {
        set({ busy: { ...state.busy, [id]: true } })
        socket.send({ type: 'subscribe', session_id: id })
        // The turn can end between the fetch and the subscribe; then no replay comes. Fetch again.
        replayTimer[paneId] = window.setTimeout(() => {
          const pane = state[paneId]
          if (pane?.activeId === id && liveIndex(pane.entries) === -1) void actions.open(id, true, paneId)
        }, 1500)
      }
    } catch (error) {
      if (state[paneId]?.activeId !== id) return
      setPane(paneId, { loading: false })
      if (error instanceof ApiError && error.status === 404) {
        if (paneId === 'side') actions.closeSide()
        else actions.newChat()
        toast('That chat no longer exists.', 'error')
      } else if (!quiet) {
        fail(error)
      }
    }
  },

  newChat(paneId: PaneId = 'main'): void {
    window.clearTimeout(replayTimer[paneId])
    pendingRequest[paneId] = null
    if (paneId === 'main') {
      sessionStorage.removeItem('jarvis.session')
      set({ sidebar: false })
    }
    setPane(paneId, { ...emptyPane(), route: routeFor(null, state.app) })
  },

  /**
   * Show the main chat's side chat in a pane beside it, for a question that must not touch the main thread.
   * A chat has one side chat: the server makes it the first time and gives back the same one after that.
   */
  async sideChat(): Promise<void> {
    const source = state.main.activeId
    if (!source) return toast('Send a message first. A side chat starts as a copy of this chat.')
    const parent = state.sessions.find((item) => item.id === source) ?? state.known[source]
    if (!parent?.side) {
      // An empty pane: the side chat knows the main chat, but shows only its own messages. The copy is made
      // when the first side message is sent, so opening and closing the pane leaves no empty side chat behind.
      set({ side: { ...emptyPane(), forkOf: source, route: state.main.route } })
      return
    }
    try {
      const fork = await api.fork(source)
      upsertSession(fork)
      set({ side: { ...emptyPane(), activeId: fork.id, loading: true } })
      await actions.open(fork.id, true, 'side')
    } catch (error) { fail(error) }
  },

  /** Make the side chat that the side pane shows, then send its first message. */
  async startSide(content: Block[]): Promise<void> {
    const source = state.side?.forkOf
    if (!source) return
    try {
      const fork = await api.fork(source)
      upsertSession(fork)
      patchSession(source, { side: fork.id })
      if (state.side?.forkOf !== source) return // the pane closed or changed while the copy was made
      setPane('side', { activeId: fork.id, forkOf: null })
      actions.send(content, 'side')
    } catch (error) { fail(error) }
  },

  closeSide(): void {
    window.clearTimeout(replayTimer.side)
    pendingRequest.side = null
    set({ side: null, modelPicker: state.modelPicker === 'side' ? null : state.modelPicker })
  },

  /** Send a message. Returns false when it could not be sent, so the composer keeps the text. */
  send(content: Block[], paneId: PaneId = 'main'): boolean {
    const pane = state[paneId]
    if (!pane || !content.length) return false
    if (!state.online) {
      toast('Jarvis is offline. Your message stays in the box.', 'error')
      return false
    }
    if (paneId === 'side' && !pane.activeId && pane.forkOf) {
      void actions.startSide(content)
      return true
    }
    if (pane.activeId ? state.busy[pane.activeId] : pendingRequest[paneId] !== null) {
      // A turn is running: steer it with this message. If the provider cannot be steered, the server
      // says so and the message stays in the queue until the turn ends.
      const item: QueueItem = { id: ++sequence, content, steering: Boolean(pane.activeId) }
      setPane(paneId, { queue: [...pane.queue, item] })
      if (pane.activeId) socket.send({ type: 'steer', session_id: pane.activeId, content, request_id: `s${item.id}` })
      return true
    }
    const message: Record<string, unknown> = { type: 'send', session_id: pane.activeId, content, permission_mode: state.mode }
    if (pane.route.provider) {
      message.provider = pane.route.provider
      if (pane.route.model) message.model = pane.route.model
    }
    if (state.effort) message.effort = state.effort
    if (!pane.activeId) {
      pendingRequest[paneId] = `r${++sequence}`
      message.request_id = pendingRequest[paneId]
      if (state.project) message.cwd = state.project // the new chat works in the open project's folder
    } else {
      set({ busy: { ...state.busy, [pane.activeId]: true } })
    }
    setPane(paneId, { entries: [...pane.entries, { role: 'user', key: `u${++sequence}`, content }, emptyTurn(`live${++sequence}`)] })
    socket.send(message)
    return true
  },

  // --- projects --------------------------------------------------------------------

  async loadProjects(): Promise<void> {
    try {
      set({ projects: (await api.projects()).projects })
    } catch { /* the home screen shows no recent projects */ }
  },

  /** Open a folder as the project: new chats start there and the chat list shows its chats. */
  async openProject(path: string): Promise<void> {
    try {
      const project = await api.openProject(path)
      set({ projects: [project, ...state.projects.filter((item) => item.path !== project.path)], project: project.path, folderPicker: false })
      writeText('jarvis.project', project.path)
      actions.newChat()
      await actions.loadSessions(state.query)
    } catch (error) { fail(error) }
  },

  /** Close the project. New chats start in the folder Jarvis was started in. */
  closeProject(): void {
    set({ project: null })
    writeText('jarvis.project', null)
    actions.newChat()
    void actions.loadSessions(state.query)
  },

  /** Take a project off the recent list on the home screen. The chat list keeps it. */
  async hideRecentProject(path: string): Promise<void> {
    try {
      await api.hideRecentProject(path)
      set({ projects: state.projects.map((item) => (item.path === path ? { ...item, recent: false } : item)) })
    } catch (error) { fail(error) }
  },

  async removeProject(path: string): Promise<void> {
    try {
      await api.removeProject(path)
      set({ projects: state.projects.filter((item) => item.path !== path) })
      if (state.project === path) actions.closeProject()
    } catch (error) { fail(error) }
  },

  /** Ask for a folder: the system dialog in the desktop app, the folder browser in a web browser. */
  async chooseFolder(): Promise<void> {
    const desktop = (window as unknown as { pywebview?: { api?: { pick_folder?: () => Promise<string | null> } } }).pywebview?.api
    if (desktop?.pick_folder) {
      try {
        const path = await desktop.pick_folder()
        if (path) await actions.openProject(path)
      } catch (error) { fail(error) }
      return
    }
    set({ folderPicker: true })
  },

  closeFolderPicker(): void { set({ folderPicker: false }) },

  /** Start a new chat in a folder from the list, or with no project (null). */
  startChatIn(path: string | null): void {
    set({ project: path })
    writeText('jarvis.project', path)
    actions.newChat()
  },

  /** Show a side chat in the pane beside the main chat. */
  async openSide(id: string): Promise<void> {
    if (state.side?.activeId === id) return
    set({ side: { ...emptyPane(), activeId: id, loading: true }, sidebar: false })
    await actions.open(id, true, 'side')
  },

  /** Stop the running turn of a chat that is not open here, such as a session this chat started. */
  async stopSession(id: string): Promise<void> {
    try {
      await api.stopSession(id)
    } catch (error) { fail(error) }
  },

  /** Open a right-hand pane, or bring it to the front; close it when it is already in front. */
  toggleTool(kind: ToolPane): void {
    if (state.tool === kind) return actions.closeTool(kind)
    set({ tools: state.tools.includes(kind) ? state.tools : [...state.tools, kind], tool: kind })
  },

  showTool(kind: ToolPane): void {
    set({ tools: state.tools.includes(kind) ? state.tools : [...state.tools, kind], tool: kind })
  },

  closeTool(kind: ToolPane): void {
    const tools = state.tools.filter((item) => item !== kind)
    set({ tools, tool: state.tool === kind ? tools[tools.length - 1] ?? null : state.tool })
  },

  openFile(path: string | null): void {
    set({ filePath: path, tools: state.tools.includes('files') ? state.tools : [...state.tools, 'files'], tool: 'files' })
  },

  /** Fetch the row of a side chat, which the chat list leaves out. */
  async loadSide(id: string): Promise<void> {
    if (state.known[id]) return
    try {
      const { session } = await api.session(id)
      set({ known: { ...state.known, [session.id]: session } })
    } catch { /* it was deleted; the parent row shows no side chat */ }
  },

  sendQueued(paneId: PaneId = 'main'): void {
    const pane = state[paneId]
    if (!pane?.queue.length) return
    if (paneBusy(pane, state) || pane.queue[0].steering) return
    const [next, ...rest] = pane.queue
    setPane(paneId, { queue: rest })
    actions.send(next.content, paneId)
  },

  /** Answer a question card. */
  answer(id: string, answer: string, paneId: PaneId = 'main'): void {
    const activeId = state[paneId]?.activeId
    if (!activeId) return
    if (!socket.sendNow({ type: 'answer', session_id: activeId, id, answer })) {
      toast('Jarvis is offline. Answer again when it is back.', 'error')
    }
  },

  dropQueued(index: number, paneId: PaneId = 'main'): void {
    const pane = state[paneId]
    if (pane) setPane(paneId, { queue: pane.queue.filter((_, position) => position !== index) })
  },

  retry(paneId: PaneId = 'main'): void {
    const lastUser = [...(state[paneId]?.entries ?? [])].reverse().find((entry) => entry.role === 'user')
    if (lastUser && lastUser.role === 'user') actions.send(lastUser.content, paneId)
  },

  cancel(paneId: PaneId = 'main'): void {
    const activeId = state[paneId]?.activeId
    if (activeId) socket.sendNow({ type: 'cancel', session_id: activeId })
  },

  approve(id: string, decision: 'once' | 'always' | 'deny', paneId: PaneId = 'main'): void {
    const activeId = state[paneId]?.activeId
    if (!activeId) return
    if (!socket.sendNow({ type: 'approve', session_id: activeId, id, decision })) {
      toast('Jarvis is offline. Answer again when it is back.', 'error')
    }
  },

  async rename(id: string, title: string): Promise<void> {
    try {
      upsertSession(await api.renameSession(id, title))
    } catch (error) { fail(error) }
  },

  /** The user looked at a chat: its news is read and its unread mark goes, in every UI. */
  async seen(id: string): Promise<void> {
    const known = state.known[id]
    if (known) patchSession(id, { seen_at: Math.max(known.finished_at ?? 0, known.seen_at ?? 0), unread: false })
    try {
      upsertSession(await api.seen(id))
    } catch { /* it was deleted, or Jarvis is offline; the dot stays until the next look */ }
  },

  /** Pin, mark as unread, archive or move a chat. An archived chat leaves the main pane. */
  async mark(id: string, marks: ChatMarks): Promise<void> {
    try {
      upsertSession(await api.markSession(id, marks))
      if (marks.archived && state.main.activeId === id) {
        actions.closeSide()
        actions.newChat()
      }
    } catch (error) { fail(error) }
  },

  /** Fork: open a new chat that starts with a copy of this chat's messages. */
  async duplicate(id: string): Promise<void> {
    try {
      const copy = await api.duplicateSession(id)
      upsertSession(copy)
      actions.closeSide()
      await actions.open(copy.id)
    } catch (error) { fail(error) }
  },

  async loadSections(): Promise<void> {
    try {
      set({ sections: (await api.sections()).sections })
    } catch { /* the chat list works without sections */ }
  },

  async createSection(name: string, chatId: string): Promise<void> {
    try {
      const section = await api.createSection(name)
      set({ sections: [...state.sections, section] })
      await actions.mark(chatId, { section_id: section.id })
    } catch (error) { fail(error) }
  },

  /** Remove a section. Its chats stay in the list. */
  async deleteSection(id: string): Promise<void> {
    try {
      await api.deleteSection(id)
      set({ sections: state.sections.filter((item) => item.id !== id) })
      for (const chat of Object.values(state.known)) if (chat.section_id === id) patchSession(chat.id, { section_id: null })
    } catch (error) { fail(error) }
  },

  async remove(id: string): Promise<void> {
    try {
      await api.deleteSession(id)
      const side = state.known[id]?.side // deleted with its chat
      const known = { ...state.known }
      delete known[id]
      if (side) delete known[side]
      set({ sessions: state.sessions.filter((item) => item.id !== id), found: state.found && state.found.filter((item) => item.id !== id), known })
      if (state.side && (state.side.activeId === id || state.side.activeId === side)) actions.closeSide()
      if (state.main.activeId === id) actions.newChat()
    } catch (error) { fail(error) }
  },

  /**
   * Go back to just before one of the user's messages. "edit" puts the message back in the box;
   * "again" sends it again unchanged. The server's message shows as a notice.
   */
  async rewind(messageId: number, restoreFiles: boolean, then: 'edit' | 'again', paneId: PaneId = 'main'): Promise<void> {
    const pane = state[paneId]
    if (!pane?.activeId) return
    if (paneBusy(pane, state)) return toast('Wait for Jarvis to finish, or stop it first.')
    const activeId = pane.activeId
    try {
      const result = await api.rewind(activeId, messageId, restoreFiles)
      await actions.open(activeId, true, paneId)
      if (state[paneId]?.activeId !== activeId) return
      addNotice(paneId, 'info', result.message)
      if (then === 'again') actions.send(result.content, paneId)
      else draftTargets[paneId]?.(result.text, result.content.filter((block) => block.type !== 'text'))
    } catch (error) { fail(error) }
  },

  /** Take back the file changes of the chat's last turn. The answer shows as a notice in the transcript. */
  async undo(paneId: PaneId = 'main'): Promise<void> {
    const pane = state[paneId]
    if (!pane?.activeId) return toast('There is nothing to undo yet.')
    if (paneBusy(pane, state)) return toast('Wait for Jarvis to finish, or stop it first.')
    const activeId = pane.activeId
    try {
      const result = await api.undo(activeId)
      const after = state[paneId]
      if (after?.activeId !== activeId) return
      const changed = result.restored.length + result.deleted.length
      const text = result.message || (changed ? `Undid the changes to ${changed} ${changed === 1 ? 'file' : 'files'}.` : 'There were no file changes to undo.')
      addNotice(paneId, result.skipped.length ? 'warning' : 'info', text, true)
    } catch (error) { fail(error) }
  },

  async compact(paneId: PaneId = 'main'): Promise<void> {
    const activeId = state[paneId]?.activeId
    if (!activeId) return toast('There is nothing to shorten yet.')
    try {
      const { message } = await api.compact(activeId)
      toast(message)
      void actions.open(activeId, true, paneId)
    } catch (error) { fail(error) }
  },

  /** Pick a model. In the main chat the choice is also saved as the default for new chats. */
  async setRoute(provider: string, model: string, paneId: PaneId = 'main'): Promise<void> {
    setPane(paneId, { route: { provider, model } })
    set({ modelPicker: null })
    if (paneId !== 'main') return
    try {
      const chat = await api.setChat({ provider, model })
      if (state.app) set({ app: { ...state.app, chat } })
    } catch (error) { fail(error) }
  },

  async setEffort(effort: string | null): Promise<void> {
    set({ effort })
    try {
      const chat = await api.setChat({ effort })
      if (state.app) set({ app: { ...state.app, chat } })
    } catch (error) { fail(error) }
  },

  async setMode(mode: string): Promise<void> {
    set({ mode })
    try {
      const chat = await api.setChat({ permission_mode: mode })
      if (state.app) set({ app: { ...state.app, chat } })
    } catch (error) { fail(error) }
  },

  openSettings(tab: SettingsTab | null): void { set({ settings: tab, modelPicker: null }) },
  openModelPicker(pane: PaneId | null): void { set({ modelPicker: pane }) },
  toggleSidebar(open?: boolean): void { set({ sidebar: open ?? !state.sidebar }) },
  /** Collapse or show the chat list. On a narrow window this opens the drawer instead. */
  toggleChatList(): void {
    if (window.matchMedia('(max-width: 767px)').matches) {
      set({ sidebar: !state.sidebar })
      return
    }
    const hidden = !state.sidebarHidden
    try { localStorage.setItem('jarvis.sidebarHidden', hidden ? '1' : '0') } catch { /* storage is blocked */ }
    set({ sidebarHidden: hidden })
  },
  dismissToast(): void { set({ toast: null }) },
}

/** True while the main chat has a turn in progress. */
export const selectBusy = (current: State): boolean => paneBusy(current.main, current)
