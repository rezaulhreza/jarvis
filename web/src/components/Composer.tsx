import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { ArrowUp, AudioLines, Camera, Check, ChevronDown, ChevronRight, Circle, CircleDot, FileText, Loader2, Mic, Paperclip, ShieldOff, Square, X } from 'lucide-react'
import clsx from 'clsx'
import { api, ApiError } from '../lib/api'
import { BUILT_IN_COMMANDS } from '../lib/commands'
import { canUseCamera, setCaptureTarget, toggleCamera, useCamera } from '../lib/camera'
import { exactTime, modeInfo, modelName, oneLine, untilTime } from '../lib/format'
import { actions, paneBusy, setDraftTarget, toast, usePane, usePaneId, useStore } from '../lib/store'
import { userText } from '../lib/turn'
import type { Block } from '../lib/types'
import { configureVoice, dismissVoiceError, finishListening, stopVoice, toggleHandsFree, togglePushToTalk, useVoice, voiceSupport } from '../lib/voice'
import { Menu } from './Menu'
import { openPicture, openText } from '../lib/preview'
import { UsageMeter } from './UsageMeter'
import { VoiceBar } from './VoiceMode'

interface Attachment { id: number; name: string; status: 'uploading' | 'ready' | 'error'; block?: Block; error?: string }

interface Command { name: string; detail: string; run: (args: string) => void; needsArgs?: boolean }

let attachmentId = 0
const NO_VOICE = { listen: false, speak: false, serverStt: false, serverTts: false }
const IDLE_VOICE: ReturnType<typeof useVoice> = {
  phase: 'idle', handsFree: false, muted: false, heard: false, interim: '', said: '', pending: '', question: '', sentence: '',
  error: null, speakingKey: null, demo: null,
}

/** The task list Jarvis keeps for the work in progress. */
function Tasks() {
  const todos = usePane((pane) => pane.todos)
  const [open, setOpen] = useState(true)
  if (!todos.length) return null
  const done = todos.filter((item) => item.status === 'done').length
  const current = todos.find((item) => item.status === 'in_progress')
  return (
    <div className="mb-2 rounded-lg border border-line bg-surface text-[13px]">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 px-3 py-1.5 text-left">
        <ChevronRight size={13} className={clsx('shrink-0 text-muted transition-transform', open && 'rotate-90')} aria-hidden />
        <span className="font-medium">Tasks</span>
        <span className="text-muted">{done} of {todos.length} done</span>
        {!open && current && <span className="min-w-0 flex-1 truncate text-ink-2">{current.content}</span>}
      </button>
      {open && (
        <ul className="max-h-40 space-y-0.5 overflow-y-auto border-t border-line px-3 py-1.5">
          {todos.map((item, index) => (
            <li key={index} className="flex items-start gap-2">
              <span className="mt-[3px] shrink-0" aria-hidden>
                {item.status === 'done' ? <Check size={13} className="text-ok" />
                  : item.status === 'in_progress' ? <CircleDot size={13} className="text-accent" /> : <Circle size={13} className="text-muted" />}
              </span>
              <span className={clsx('min-w-0 [overflow-wrap:anywhere]', item.status === 'done' && 'text-muted line-through', item.status === 'in_progress' && 'font-medium')}>
                {item.content}
                <span className="sr-only">{item.status === 'done' ? ' (done)' : item.status === 'in_progress' ? ' (in progress)' : ''}</span>
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

/** The tightest usage window of the provider in use, shown only when it is getting close to the limit. */
function LimitWarning() {
  const windows = usePane((pane, state) => (pane.route.provider ? state.limits[pane.route.provider]?.windows : undefined))
  const tightest = windows?.reduce<(typeof windows)[number] | null>((worst, item) => (!worst || item.used > worst.used ? item : worst), null)
  if (!tightest || tightest.used < 0.7) return null
  const percent = Math.min(Math.round(tightest.used * 100), 100)
  const title = `${percent}% of the ${tightest.name} limit used` + (tightest.resets_at ? `. Resets ${untilTime(tightest.resets_at)} (${exactTime(tightest.resets_at)}).` : '.')
  return (
    <span role="img" aria-label={title} title={title}
      className={clsx('mono whitespace-nowrap rounded px-1.5 py-px text-[11.5px]', tightest.used >= 0.9 ? 'bg-danger-soft text-danger' : 'bg-warn-soft text-warn')}>
      {tightest.name} {percent}%
    </span>
  )
}

export function Composer() {
  const app = useStore((state) => state.app)
  const pane = usePaneId()
  const isMain = pane === 'main'
  const busy = usePane(paneBusy)
  const route = usePane((current) => current.route)
  const effort = useStore((state) => state.effort)
  const mode = useStore((state) => state.mode)
  const queue = usePane((current) => current.queue)
  const workflows = useStore((state) => state.workflows)
  const online = useStore((state) => state.online)
  const activeId = usePane((current) => current.activeId)
  const voiceState = useVoice()
  // Voice belongs to the main chat. The side chat's composer shows no voice state.
  const voice = isMain ? voiceState : IDLE_VOICE

  const [text, setText] = useState('')
  const [attachments, setAttachments] = useState<Attachment[]>([])
  const [menu, setMenu] = useState<'mode' | 'effort' | null>(null)
  const [selected, setSelected] = useState(0)
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLTextAreaElement>(null)
  const picker = useRef<HTMLInputElement>(null)

  const support = isMain ? voiceSupport(app?.capabilities) : NO_VOICE
  const uploading = attachments.some((item) => item.status === 'uploading')
  const ready = attachments.filter((item) => item.status === 'ready' && item.block)
  const canSend = (text.trim().length > 0 || ready.length > 0) && !uploading

  // --- attachments -------------------------------------------------------------

  const addFiles = useCallback((files: File[]) => {
    for (const file of files) {
      const id = ++attachmentId
      setAttachments((current) => [...current, { id, name: file.name || 'pasted file', status: 'uploading' }])
      api.attach(file).then(
        (block) => setAttachments((current) => current.map((item) => (item.id === id ? { ...item, status: 'ready', block } : item))),
        (error: unknown) => setAttachments((current) => current.map((item) => (item.id === id
          // The chip shows the name already, so a message that starts with it drops it.
          ? { ...item, status: 'error', error: error instanceof ApiError ? error.message.replace(`${file.name}: `, '') : 'The file could not be read.' } : item))),
      )
    }
    input.current?.focus()
  }, [])

  useEffect(() => {
    let depth = 0
    const hasFiles = (event: DragEvent) => Array.from(event.dataTransfer?.types ?? []).includes('Files')
    const enter = (event: DragEvent) => { if (hasFiles(event)) { depth += 1; setDragging(true) } }
    const leave = (event: DragEvent) => { if (hasFiles(event)) { depth = Math.max(depth - 1, 0); if (!depth) setDragging(false) } }
    const over = (event: DragEvent) => { if (hasFiles(event)) event.preventDefault() }
    const drop = (event: DragEvent) => {
      if (!hasFiles(event)) return
      event.preventDefault()
      depth = 0
      setDragging(false)
      addFiles(Array.from(event.dataTransfer?.files ?? []))
    }
    // Files dropped anywhere on this chat's pane are attached to this chat.
    const zone = input.current?.closest<HTMLElement>('[data-pane]') ?? window
    const events: [string, (event: DragEvent) => void][] = [['dragenter', enter], ['dragleave', leave], ['dragover', over], ['drop', drop]]
    for (const [name, handler] of events) zone.addEventListener(name, handler as EventListener)
    return () => { for (const [name, handler] of events) zone.removeEventListener(name, handler as EventListener) }
  }, [addFiles])

  // --- camera ------------------------------------------------------------------

  const cameraOpen = useCamera().open
  // A picture taken in the camera preview becomes an attachment of the main chat's message.
  useEffect(() => {
    if (!isMain) return
    setCaptureTarget((block) => {
      setAttachments((current) => [...current, { id: ++attachmentId, name: 'Camera picture', status: 'ready', block }])
      input.current?.focus()
    })
    return () => setCaptureTarget(null)
  }, [isMain])

  // A message taken back by a rewind comes here to be edited and sent again.
  useEffect(() => {
    setDraftTarget(pane, (draft, blocks) => {
      setText(draft)
      setAttachments(blocks.map((block) => ({
        id: ++attachmentId, name: 'name' in block && block.name ? block.name : block.type === 'image' ? 'Picture' : 'Attachment', status: 'ready' as const, block,
      })))
      window.setTimeout(() => input.current?.focus(), 0)
    })
    return () => setDraftTarget(pane, null)
  }, [pane])

  // --- voice -------------------------------------------------------------------

  useEffect(() => {
    if (!isMain) return
    configureVoice(app?.capabilities, (heard) => {
      setText((current) => (current.trim() ? `${current.trimEnd()} ${heard}` : heard))
      input.current?.focus()
    })
  }, [app?.capabilities, isMain])

  // --- text and sending --------------------------------------------------------

  // Grow with the text. The CSS max-height caps it; past that the box scrolls.
  const fit = useCallback(() => {
    const element = input.current
    if (!element) return
    element.style.height = 'auto'
    if (element.scrollHeight > 0) element.style.height = `${element.scrollHeight}px`
    // Show a scrollbar only once the text is taller than the box may grow.
    element.style.overflowY = element.scrollHeight > element.clientHeight + 1 ? 'auto' : 'hidden'
  }, [])
  useLayoutEffect(fit, [fit, text])
  useEffect(() => {
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [fit])

  useEffect(() => {
    // Focus the box on a new chat, but never take focus from something the user is on (an approval card).
    const active = document.activeElement
    if (!active || active === document.body) input.current?.focus()
  }, [activeId])

  const commands = useMemo<Command[]>(() => [
    { name: 'new', detail: 'Start a new chat', run: () => actions.newChat(pane) },
    { name: 'model', detail: 'Choose a model', run: () => actions.openModelPicker(pane) },
    { name: 'mode', detail: 'Change what Jarvis may do without asking', run: () => setMenu('mode') },
    { name: 'effort', detail: 'Set how hard the model thinks', run: () => setMenu('effort') },
    { name: 'undo', detail: 'Put back the files Jarvis last changed', run: () => void actions.undo(pane) },
    { name: 'compact', detail: 'Shorten the chat with a summary', run: () => void actions.compact(pane) },
    { name: 'side', detail: 'Ask a side question in a copy of this chat', run: () => void actions.sideChat() },
    { name: 'goal', detail: 'Keep going until something is true, for example /goal the tests pass', needsArgs: true,
      run: (args) => (args ? void actions.setGoal(args, pane) : toast('Write what should be true after /goal.')) },
    { name: 'clear', detail: 'Leave this chat and start an empty one', run: () => actions.newChat(pane) },
    { name: 'settings', detail: 'Open settings', run: () => actions.openSettings('models') },
    // Workflows: saved prompts. $ARGUMENTS in the body takes what is typed after the name.
    // A workflow saved under a built-in name (from the settings file) would never run, so it is left out.
    ...workflows.filter((workflow) => !BUILT_IN_COMMANDS.includes(workflow.name)).map((workflow): Command => ({
      name: workflow.name,
      detail: workflow.description || 'Workflow',
      run: (args) => {
        const text = workflow.body.includes('$ARGUMENTS') ? workflow.body.split('$ARGUMENTS').join(args) : args ? `${workflow.body}\n\n${args}` : workflow.body
        actions.send([{ type: 'text', text: text.trim() }], pane)
      },
    })),
  ], [pane, workflows])

  const slash = /^\/[\w-]*$/.test(text) ? text.slice(1) : null
  const matches = slash === null ? [] : commands.filter((command) => command.name.startsWith(slash))
  const pick = Math.min(selected, Math.max(matches.length - 1, 0))

  function runCommand(command: Command, complete = false) {
    setSelected(0)
    if (complete || command.needsArgs) {
      setText(`/${command.name} `) // the command takes text after its name
      return
    }
    setText('')
    command.run('')
  }

  function send() {
    if (!canSend) return
    const typed = /^\/([\w-]+)(?:\s+([\s\S]*))?$/.exec(text.trim())
    const command = typed && !ready.length ? commands.find((item) => item.name === typed[1]) : undefined
    if (command) {
      setText('')
      command.run((typed?.[2] ?? '').trim())
      return
    }
    const content: Block[] = ready.map((item) => item.block as Block)
    if (text.trim()) content.push({ type: 'text', text: text.trim() })
    if (!actions.send(content, pane)) return
    setText('')
    setAttachments([])
  }

  /** Take a queued message back into the box to change it. */
  function editQueued(index: number) {
    const item = queue[index]
    if (!item || item.steering) return
    actions.dropQueued(index, pane)
    setText(userText(item.content))
    setAttachments(item.content.filter((block) => block.type !== 'text').map((block) => ({
      id: ++attachmentId, name: 'name' in block && block.name ? block.name : 'attachment', status: 'ready' as const, block,
    })))
    input.current?.focus()
  }

  function onKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    // Enter confirms a word in an input method editor; it must not send then.
    if (event.nativeEvent.isComposing || event.keyCode === 229) return
    if (matches.length) {
      if (event.key === 'ArrowDown') { event.preventDefault(); setSelected((pick + 1) % matches.length); return }
      if (event.key === 'ArrowUp') { event.preventDefault(); setSelected((pick - 1 + matches.length) % matches.length); return }
      if (event.key === 'Enter' || event.key === 'Tab') { event.preventDefault(); runCommand(matches[pick], event.key === 'Tab'); return }
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setText(''); return }
    }
    if (event.key === 'ArrowUp' && !text && !attachments.length) {
      // Up in an empty box brings back the last queued message.
      const last = queue.map((item) => item.steering).lastIndexOf(false)
      if (last !== -1) { event.preventDefault(); editQueued(last); return }
    }
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      send()
    }
  }

  function onPaste(event: React.ClipboardEvent) {
    const files = Array.from(event.clipboardData.files)
    if (files.length) {
      event.preventDefault()
      addFiles(files)
    }
  }

  const modeOptions = (app?.modes ?? []).map((value) => ({ value, label: modeInfo(value).label, detail: modeInfo(value).detail, risky: modeInfo(value).risky }))
  const permissions = modeInfo(mode)
  const effortOptions = [
    { value: '', label: 'Default', detail: "The model decides." },
    ...(app?.efforts ?? []).map((value) => ({ value, label: value === 'xhigh' ? 'Extra high' : value[0].toUpperCase() + value.slice(1) })),
  ]
  const providerLabel = app?.providers.find((row) => row.id === route.provider)?.label
  const shownModel = modelName(app?.providers, route.provider, route.model)
  const listening = voice.phase === 'listening'

  if (voice.handsFree) {
    // Voice mode: the voice bar takes the place of the message box.
    return (
      <div className="shrink-0 border-t border-line px-4 pb-5 pt-4 sm:px-8 sm:pb-6">
        <div className="mx-auto w-full max-w-[52rem]">
          <Tasks />
          <VoiceBar />
        </div>
      </div>
    )
  }

  return (
    <div className="shrink-0 px-3 pb-3 sm:px-6 sm:pb-4">
      {/* A container: a side chat is narrower than the window, so the toolbar fits itself to this box, not to the screen. */}
      <div className="@container relative mx-auto w-full max-w-[52rem]">
        <Tasks />
        {queue.length > 0 && (
          <div className="mb-2 space-y-1">
            {queue.map((item, index) => (
              <div key={item.id} className="flex items-center gap-2 rounded-lg border border-dashed border-line-strong px-3 py-1.5 text-[13px] text-ink-2">
                <span className="shrink-0 text-muted" title={item.steering ? 'Jarvis reads this before its next step' : 'Sent when Jarvis finishes'}>
                  {item.steering ? 'Steering' : busy ? 'Queued' : 'Not sent'}
                </span>
                <span className="min-w-0 flex-1 truncate">{oneLine(userText(item.content) || 'Attachment', 120)}</span>
                {!busy && index === 0 && <button type="button" className="btn btn-sm" onClick={() => actions.sendQueued(pane)}>Send now</button>}
                {!item.steering && <button type="button" className="btn btn-ghost btn-sm" onClick={() => editQueued(index)}>Edit</button>}
                {!item.steering && (
                  <button type="button" className="icon-btn !h-6 !w-6" aria-label="Remove queued message" onClick={() => actions.dropQueued(index, pane)}><X size={14} /></button>
                )}
              </div>
            ))}
          </div>
        )}

        {matches.length > 0 && (
          <div role="listbox" aria-label="Commands" className="pop absolute bottom-full left-0 z-20 mb-2 max-h-72 w-96 max-w-full overflow-y-auto rounded-lg border border-line bg-surface p-1 shadow-pop">
            {matches.map((command, index) => (
              <button key={command.name} type="button" role="option" aria-selected={index === pick}
                onMouseEnter={() => setSelected(index)} onClick={() => runCommand(command)}
                className={clsx('flex w-full items-baseline gap-3 rounded-md px-2.5 py-1.5 text-left', index === pick && 'bg-sunken')}>
                <span className="mono w-24 shrink-0 truncate text-[13px]">/{command.name}</span>
                <span className="text-[13px] text-muted">{command.detail}</span>
              </button>
            ))}
          </div>
        )}

        <div className={clsx('rounded-xl border bg-surface shadow-[0_1px_2px_rgb(16_24_40/0.05)] transition-colors focus-within:border-accent',
          dragging ? 'border-accent' : 'border-line-strong')}>
          {/* Dictation and read-aloud. Voice mode shows the voice bar instead of this box. */}
          {(voice.phase !== 'idle' || voice.error) && (
            <div className="flex items-center gap-2 border-b border-line px-3 py-2 text-[13.5px]" role="status">
              {voice.error ? (
                <>
                  {/* The server's sentences name commands in backticks, such as `jarvis voice setup`. */}
                  <span className="min-w-0 flex-1 text-danger [overflow-wrap:anywhere]">
                    {voice.error.split('`').map((part, index) => (index % 2 ? <code key={index} className="mono rounded bg-sunken px-1 text-[12.5px] text-ink">{part}</code> : part))}
                  </span>
                  <button type="button" className="icon-btn !h-6 !w-6" aria-label="Dismiss" onClick={dismissVoiceError}><X size={14} /></button>
                </>
              ) : (
                <>
                  <span className={clsx('h-2 w-2 shrink-0 rounded-full', listening ? (voice.heard ? 'bg-danger' : 'pulse bg-danger') : voice.phase === 'speaking' ? 'bg-accent' : 'pulse bg-muted')} aria-hidden />
                  <span className="min-w-0 flex-1 truncate">
                    {listening ? (voice.interim || (voice.heard ? 'Listening' : 'Listening. Start talking.'))
                      : voice.phase === 'transcribing' ? 'Writing down what you said' : 'Speaking'}
                  </span>
                  {listening && <button type="button" className="btn btn-sm" onClick={finishListening}>Done</button>}
                  <button type="button" className="btn btn-sm" onClick={stopVoice}>{voice.phase === 'speaking' ? 'Stop' : 'Cancel'}</button>
                </>
              )}
            </div>
          )}

          {attachments.length > 0 && (
            <div className="flex flex-wrap gap-2 px-3 pt-3">
              {attachments.map((item) => (
                <div key={item.id} title={item.error}
                  className={clsx('flex max-w-full items-center gap-2 rounded-lg border py-1 pl-1.5 pr-1 text-[13px]',
                    item.status === 'error' ? 'border-danger/50 bg-danger-soft' : 'border-line bg-sunken')}>
                  {item.status === 'uploading' ? <Loader2 size={14} className="spin mx-1 text-muted" aria-label="Uploading" />
                    : item.block?.type === 'image' ? (
                      <button type="button" data-picture onClick={(event) => openPicture(event.currentTarget)} aria-label={`Open ${item.name} full size`} className="shrink-0">
                        <img src={`data:${item.block.media_type};base64,${item.block.data}`} alt={item.name} className="h-9 w-9 rounded object-cover" />
                      </button>
                    ) : <FileText size={15} className="mx-1 shrink-0 text-muted" aria-hidden />}
                  <span className="min-w-0">
                    {item.block?.type === 'document' ? (
                      // A document goes to the model as its text: a click shows exactly that text.
                      <button type="button" className="block max-w-[14rem] truncate text-left hover:underline" title="Show the text Jarvis gets"
                        onClick={() => item.block?.type === 'document' && openText(item.name, item.block.text, 'This is the text Jarvis gets from the file.')}>
                        {item.name} <span className="text-[11px] text-muted">{(item.block.kind || item.name.split('.').pop() || '').toUpperCase().slice(0, 5)}</span>
                      </button>
                    ) : <span className="block max-w-[14rem] truncate">{item.name}</span>}
                    {item.status === 'error' && <span className="block max-w-[18rem] text-[12px] text-danger">{item.error}</span>}
                  </span>
                  <button type="button" className="icon-btn !h-6 !w-6" aria-label={`Remove ${item.name}`}
                    onClick={() => setAttachments((current) => current.filter((other) => other.id !== item.id))}><X size={14} /></button>
                </div>
              ))}
            </div>
          )}

          <textarea
            ref={input}
            rows={1}
            value={text}
            onChange={(event) => { setText(event.target.value); setSelected(0); if (voice.error) dismissVoiceError() }}
            onKeyDown={onKeyDown}
            onPaste={onPaste}
            placeholder={dragging ? 'Drop the files to attach them' : busy ? 'Send more while Jarvis works' : 'Ask Jarvis, or type / for commands'}
            aria-label="Message"
            className="block max-h-[40vh] w-full resize-none bg-transparent px-3.5 pb-1 pt-3 leading-[1.5] outline-none placeholder:text-muted"
          />

          <div className="flex items-center gap-0.5 px-1.5 pb-1.5 pt-1">
            <input ref={picker} type="file" multiple hidden onChange={(event) => { addFiles(Array.from(event.target.files ?? [])); event.target.value = '' }} />
            <button type="button" className="icon-btn" aria-label="Attach files" title="Attach files" onClick={() => picker.current?.click()}><Paperclip size={17} /></button>
            {isMain && canUseCamera() && (
              <button type="button" className={clsx('icon-btn', cameraOpen && '!bg-accent-soft !text-accent')} aria-pressed={cameraOpen}
                aria-label={cameraOpen ? 'Close the camera' : 'Open the camera'} title={cameraOpen ? 'Close the camera' : 'Show Jarvis something with the camera'}
                onClick={toggleCamera}><Camera size={17} /></button>
            )}
            {support.listen && (
              <button type="button" className={clsx('icon-btn', listening && !voice.handsFree && '!bg-danger-soft !text-danger')}
                aria-label={listening ? 'Stop and use what I said' : 'Dictate'} title={listening ? 'Stop and use what I said' : 'Dictate'}
                aria-pressed={listening && !voice.handsFree} disabled={voice.handsFree || voice.phase === 'transcribing'} onClick={togglePushToTalk}>
                <Mic size={17} />
              </button>
            )}
            {support.listen && support.speak && (
              <button type="button" className={clsx('icon-btn', voice.handsFree && '!bg-accent-soft !text-accent')}
                aria-label={voice.handsFree ? 'End voice mode' : 'Talk to Jarvis by voice'}
                title={voice.handsFree ? 'End voice mode' : 'Talk to Jarvis by voice'}
                aria-pressed={voice.handsFree} onClick={toggleHandsFree}>
                <AudioLines size={17} />
              </button>
            )}

            <div className="ml-auto flex min-w-0 items-center gap-0.5">
              <LimitWarning />
              <UsageMeter />
              <div className="hidden @lg:block">
                <Menu open={menu === 'mode'} onOpen={(open) => setMenu(open ? 'mode' : null)} options={modeOptions} value={mode}
                  onPick={(value) => void actions.setMode(value)} label="What Jarvis may do without asking">
                  <span className={clsx('flex items-center gap-1', permissions.risky && 'font-semibold text-warn')}>
                    {permissions.risky && <ShieldOff size={13} aria-hidden />} {permissions.label}
                  </span>
                  <ChevronDown size={13} className="text-muted" aria-hidden />
                </Menu>
              </div>
              <div className="hidden @xl:block">
                <Menu open={menu === 'effort'} onOpen={(open) => setMenu(open ? 'effort' : null)} options={effortOptions} value={effort ?? ''}
                  onPick={(value) => void actions.setEffort(value || null)} label="Reasoning effort">
                  {effort ? (effort === 'xhigh' ? 'Extra high' : effort[0].toUpperCase() + effort.slice(1)) : 'Effort'} <ChevronDown size={13} className="text-muted" aria-hidden />
                </Menu>
              </div>
              <button type="button" className="btn btn-ghost btn-sm min-w-0 !px-2 text-ink-2" onClick={() => actions.openModelPicker(pane)}
                aria-label={`Model: ${shownModel ?? 'automatic'}. Change model`} title={providerLabel ? `${providerLabel}: ${route.model ?? ''}` : 'Choose a model'}>
                <span className="mono max-w-[9rem] truncate text-[12.5px] @lg:max-w-[13rem]">{shownModel ?? 'Choose a model'}</span>
                <ChevronDown size={13} className="shrink-0 text-muted" aria-hidden />
              </button>
              {busy && (
                <button type="button" onClick={() => actions.cancel(pane)} aria-label="Stop" title="Stop (Esc)"
                  className="ml-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line-strong bg-surface hover:bg-sunken">
                  <Square size={13} fill="currentColor" />
                </button>
              )}
              {(!busy || canSend) && (
                <button type="button" onClick={send} disabled={!canSend || !online} aria-label={busy ? 'Send while Jarvis works' : 'Send'} title={busy ? 'Send while Jarvis works' : 'Send'}
                  className="ml-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent text-accent-ink disabled:bg-line disabled:text-muted">
                  <ArrowUp size={17} />
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Mode and effort stay reachable on a phone, where the menus above are hidden. */}
        <div className="mt-1.5 flex items-center justify-between px-1 text-[12px] text-muted @lg:hidden">
          <button type="button" className={clsx('underline-offset-2 hover:underline', permissions.risky && 'font-semibold text-warn')}
            onClick={() => setMenu(menu === 'mode' ? null : 'mode')}>
            {permissions.label}
          </button>
          {menu === 'mode' && (
            <div className="pop absolute bottom-10 left-0 z-30 w-72 max-w-full rounded-lg border border-line bg-surface p-1 shadow-pop" role="menu">
              {modeOptions.map((option) => (
                <button key={option.value} type="button" role="menuitemradio" aria-checked={option.value === mode}
                  onClick={() => { void actions.setMode(option.value); setMenu(null) }}
                  className={clsx('block w-full rounded-md px-2.5 py-1.5 text-left text-ink', option.value === mode && 'bg-accent-soft')}>
                  <span className={clsx('block text-[13.5px] font-medium', option.risky && 'text-warn')}>{option.label}</span>
                  <span className="block text-[12.5px] text-muted">{option.detail}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
