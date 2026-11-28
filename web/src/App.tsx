import { useEffect } from 'react'
import { CircleStop, MessagesSquare, PanelLeft, SquarePen, Target, WifiOff, X } from 'lucide-react'
import clsx from 'clsx'
import { Composer } from './components/Composer'
import { EmptyState } from './components/EmptyState'
import { ModelPicker } from './components/ModelPicker'
import { SettingsDialog } from './components/Settings'
import { Sidebar } from './components/Sidebar'
import { FolderPicker } from './components/Projects'
import { Toast } from './components/Toast'
import { CameraPreview } from './components/Camera'
import { PictureViewer } from './components/Preview'
import { VoiceChip, VoiceOutline } from './components/VoiceMode'
import { WakeChip } from './components/WakeWord'
import { Transcript } from './components/Transcript'
import { PaneLauncher, ToolPanes } from './components/ToolPanes'
import { StateDot } from './components/Sessions'
import { runLabel } from './lib/format'
import { actions, getState, PaneContext, paneBusy, useStore } from './lib/store'
import { shortPath } from './lib/format'
import { turnText } from './lib/turn'
import { getVoiceState, sentencesOf, startDemo, stopVoice } from './lib/voice'
import { setWakeWord, startWake } from './lib/wake'
import type { PaneId } from './lib/store'

/** One chat: its header, its conversation and its message box. */
function ChatPane({ id }: { id: PaneId }) {
  const pane = useStore((state) => state[id])
  const session = useStore((state) => {
    const activeId = state[id]?.activeId
    return activeId ? state.known[activeId] ?? state.sessions.find((item) => item.id === activeId) : undefined
  })
  const appCwd = useStore((state) => state.app?.cwd)
  const sidebarHidden = useStore((state) => state.sidebarHidden)
  const hasSide = useStore((state) => state.side !== null)
  const project = useStore((state) => state.project)
  const parentTitle = useStore((state) => (session?.parent ? state.known[session.parent]?.title ?? state.sessions.find((item) => item.id === session.parent)?.title : undefined))
  const withTools = useStore((state) => state.tools.length > 0) // the right-hand panes share the width
  // A side chat that is not made yet shows the title of the chat it will copy.
  const draftTitle = useStore((state) => {
    const source = state[id]?.forkOf
    return source ? state.known[source]?.title ?? state.sessions.find((item) => item.id === source)?.title : undefined
  })
  if (!pane) return null
  const main = id === 'main'
  const started = !main && Boolean(session?.parent) // a session the main chat (or another) started
  // The folder of the open chat, or the one a new chat starts in.
  const folder = session?.cwd ?? (pane?.activeId ? null : project) ?? appCwd ?? null
  return (
    <PaneContext.Provider value={id}>
      <section data-pane={id} aria-label={main ? 'Chat' : started ? 'Session' : 'Side chat'}
        className={clsx('flex min-w-0 flex-col bg-bg', main ? 'flex-1' : 'border-line max-lg:fixed max-lg:inset-0 max-lg:z-30 lg:shrink-0 lg:border-l',
          !main && (withTools ? 'lg:w-[min(32%,30rem)]' : 'lg:w-[min(44%,38rem)]'))}>
        <header className="chrome flex h-11 shrink-0 items-center gap-1 border-b border-line px-2">
          {main && (
            <button type="button" className={clsx('icon-btn', !sidebarHidden && 'md:hidden')} aria-label="Show the chat list" title="Show the chat list (Ctrl+B)"
              onClick={() => actions.toggleChatList()}><PanelLeft size={17} /></button>
          )}
          <span className="min-w-0 flex-1 truncate px-1.5 text-[14px] font-medium">
            {!main && !started && <span className="mr-2 rounded border border-line px-1.5 py-px text-[11.5px] font-normal text-muted">Side chat</span>}
            {started && session?.run && (
              <span className="mr-2 inline-flex items-center gap-1 rounded border border-line px-1.5 py-px align-[1px] text-[11.5px] font-normal text-muted"
                title={parentTitle ? `Started from ${parentTitle}` : undefined}>
                <StateDot run={session.run} /> {runLabel(session.run)}
              </span>
            )}
            {session?.title ?? draftTitle ?? 'New chat'}
          </span>
          {main && <VoiceChip />}
          {main && <WakeChip />}
          {session?.goal && (
            <span className="flex min-w-0 max-w-[45%] items-center gap-1 rounded-md border border-line py-0.5 pl-1.5 pr-0.5 text-[12px] text-ink-2"
              title={`Jarvis keeps going until this is true: ${session.goal}`}>
              <Target size={13} className="shrink-0 text-accent" aria-hidden />
              <span className="truncate">{session.goal}</span>
              <button type="button" className="icon-btn !h-5 !w-5 shrink-0" aria-label="Clear the goal" onClick={() => void actions.setGoal(null, id)}><X size={12} /></button>
            </span>
          )}
          {main && !session?.goal && folder && (
            <span className={clsx('mono min-w-0 max-w-[40%] shrink truncate px-1 text-[12px] text-muted', hasSide && 'max-lg:hidden')} title={folder}>{shortPath(folder)}</span>
          )}
          {main && (
            <button type="button" className="icon-btn" disabled={!pane.activeId || hasSide} aria-label="Open a side chat"
              title={session?.side ? 'Open the side chat' : 'Ask a side question in a copy of this chat'} onClick={() => void actions.sideChat()}><MessagesSquare size={17} /></button>
          )}
          {main && (
            <button type="button" className={clsx('icon-btn', !sidebarHidden && 'md:hidden')} aria-label="New chat" title="New chat (Ctrl+Shift+O)"
              onClick={() => actions.startChatIn(null)}><SquarePen size={16} /></button>
          )}
          {started && session && (session.run === 'running' || session.run === 'waiting') && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => void actions.stopSession(session.id)} title="Stop this session">
              <CircleStop size={14} aria-hidden /> Stop
            </button>
          )}
          {main && <PaneLauncher />}
          {!main && <button type="button" className="icon-btn" aria-label={started ? 'Close the session' : 'Close the side chat'} title={started ? 'Close the session' : 'Close the side chat'} onClick={() => actions.closeSide()}><X size={17} /></button>}
        </header>
        {pane.loading ? <div className="min-h-0 flex-1" aria-busy="true" />
          : pane.entries.length ? <Transcript entries={pane.entries} />
            : main || started ? <EmptyState />
              : <div className="flex min-h-0 flex-1 items-center justify-center px-6 text-[14px] text-muted">No messages yet</div>}
        <Composer />
      </section>
    </PaneContext.Provider>
  )
}

export default function App() {
  const offline = useStore((state) => state.offline)
  const app = useStore((state) => state.app)
  const settings = useStore((state) => state.settings)
  const modelPicker = useStore((state) => state.modelPicker)
  const folderPicker = useStore((state) => state.folderPicker)
  const sidebar = useStore((state) => state.sidebar)
  const sidebarHidden = useStore((state) => state.sidebarHidden)
  const title = useStore((state) => state.sessions.find((session) => session.id === state.main.activeId)?.title)

  useEffect(() => {
    void actions.init()
    startWake()
    if (import.meta.env.DEV) {
      // Development only: ?voicedemo=listening|thinking|speaking shows voice mode with a generated signal.
      startDemo(new URLSearchParams(location.search).get('voicedemo'), () => {
        const last = [...getState().main.entries].reverse().find((entry) => entry.role === 'assistant')
        return last && last.role === 'assistant' ? sentencesOf(turnText(last)) : []
      })
    }
  }, [])

  useEffect(() => {
    document.title = title ? `${title} | Jarvis` : 'Jarvis'
  }, [title])

  // The wake word is the user's own word from the voice settings.
  const wakeWord = useStore((state) => state.app?.sections.voice.wake_word)
  useEffect(() => { setWakeWord(wakeWord) }, [wakeWord])

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const state = getState()
      if (event.key === 'Escape' && !event.defaultPrevented && !state.settings && !state.modelPicker && getVoiceState().handsFree) {
        stopVoice() // Esc leaves voice mode first; the turn goes on in text
        return
      }
      if (event.key === 'Escape' && !event.defaultPrevented && !state.settings && !state.modelPicker) {
        // Escape stops the turn of the chat the keyboard is in.
        const focused = (document.activeElement?.closest('[data-pane]') as HTMLElement | null)?.dataset.pane as PaneId | undefined
        const pane: PaneId = focused === 'side' && state.side ? 'side' : 'main'
        if (state.sidebar) actions.toggleSidebar(false)
        else if (paneBusy(state[pane], state)) actions.cancel(pane)
      }
      if (!(event.metaKey || event.ctrlKey) || event.altKey) return
      const key = event.key.toLowerCase()
      // New chat: Cmd/Ctrl+N in the desktop app (a browser keeps that key for a new window), Shift+Cmd/Ctrl+O anywhere.
      if ((event.shiftKey && key === 'o') || (!event.shiftKey && key === 'n')) { event.preventDefault(); actions.startChatIn(null) }
      else if (event.shiftKey && key === 'b') { event.preventDefault(); actions.toggleTool('browser') }
      else if (event.shiftKey && key === 'f') { event.preventDefault(); actions.toggleTool('files') }
      else if (!event.shiftKey && key === 'j') { event.preventDefault(); actions.toggleTool('terminal') }
      else if (!event.shiftKey && key === 'b') { event.preventDefault(); actions.toggleChatList() }
      else if (!event.shiftKey && key === ',') { event.preventDefault(); actions.openSettings(state.settings ? null : 'models') }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <div className="flex h-full">
      {/* One chat list: a column on a wide window, a drawer on a narrow one. */}
      <div className={clsx('z-40 md:static md:flex', sidebar ? 'fixed inset-0 flex' : 'hidden', sidebarHidden && 'md:!hidden')}>
        <div className={clsx('h-full', sidebar && 'max-md:shadow-pop')}><Sidebar /></div>
        <button type="button" aria-label="Close the chat list" className="flex-1 bg-black/40 md:hidden" onClick={() => actions.toggleSidebar(false)} />
      </div>

      <main className="flex min-w-0 flex-1 flex-col">
        {offline && app && (
          <div role="status" className="flex shrink-0 items-center justify-center gap-2 border-b border-line bg-warn-soft px-3 py-1.5 text-[13.5px]">
            <WifiOff size={14} aria-hidden /> Jarvis is offline. Reconnecting.
          </div>
        )}
        <div className="flex min-h-0 flex-1">
          <ChatPane id="main" />
          <ChatPane id="side" />
          <ToolPanes />
        </div>
      </main>

      {modelPicker && <ModelPicker />}
      {settings && <SettingsDialog />}

      {folderPicker && <FolderPicker />}
      {!settings && !modelPicker && !folderPicker && <Toast />}
      <VoiceOutline />
      <CameraPreview />
      <PictureViewer />
    </div>
  )
}
