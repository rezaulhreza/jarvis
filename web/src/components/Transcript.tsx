import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { RefObject } from 'react'
import { AlertTriangle, ArrowDown, BookmarkCheck, ChevronRight, CircleHelp, Info, Pencil, RotateCcw, Square, Target, Undo2, Volume2 } from 'lucide-react'
import clsx from 'clsx'
import { compactNumber, modelName } from '../lib/format'
import { api } from '../lib/api'
import { actions, paneBusy, toast, usePane, usePaneId, useStore } from '../lib/store'
import { ASK_USER, changedFiles, turnText, userText } from '../lib/turn'
import type { AssistantEntry, Entry, Item, MemoryChange, QuestionItem, TurnError, UserEntry } from '../lib/types'
import { readAloud, useVoice, voiceSupport } from '../lib/voice'
import { CopyButton, Markdown } from './Markdown'
import { DocumentChip, FileMentions, Picture } from './Preview'
import { PlanCard, ReportGroup, SessionCard } from './Sessions'
import { ToolCard } from './ToolCard'

const ERROR_TITLES: Record<string, string> = {
  auth: 'The API key was rejected',
  signed_out: 'Sign-in needed',
  not_installed: 'Something is not installed',
  quota: 'Usage limit reached',
  rate_limit: 'Rate limit reached',
  overloaded: 'The model is not available',
  network: 'Cannot reach the model',
  not_found: 'Model not found',
  context: 'The conversation is too long',
  bad_request: 'The provider refused the request',
  refusal: 'The model declined',
}
const SETUP_KINDS = new Set(['auth', 'signed_out', 'not_installed'])
const SWITCH_KINDS = new Set(['quota', 'not_found', 'overloaded', 'network'])

function ErrorCard({ error, isLast, hadImage }: { error: TurnError; isLast: boolean; hadImage: boolean }) {
  const pane = usePaneId()
  // A provider that refuses a message with a picture often has a model that cannot see.
  const picture = hadImage && error.kind === 'bad_request'
  return (
    <div role="alert" className="rounded-lg border border-danger/40 bg-danger-soft px-4 py-3">
      <div className="flex items-start gap-2.5">
        <AlertTriangle size={17} className="mt-0.5 shrink-0 text-danger" aria-hidden />
        <div className="min-w-0 flex-1">
          <div className="font-medium">{ERROR_TITLES[error.kind] ?? 'Something went wrong'}</div>
          <div className="mt-0.5 text-[14px] text-ink-2 [overflow-wrap:anywhere]">{error.message}</div>
          {error.hint && <div className="mt-1 text-[14px] [overflow-wrap:anywhere]">{error.hint}</div>}
          {picture && <div className="mt-1 text-[14px]">If this model cannot see pictures, pick one that can, or set a vision model to describe them.</div>}
          {isLast && (
            <div className="mt-2.5 flex flex-wrap gap-2">
              <button type="button" className="btn btn-sm" onClick={() => actions.retry(pane)}>
                <RotateCcw size={13} aria-hidden /> Try again
              </button>
              {picture && (
                <>
                  <button type="button" className="btn btn-sm" onClick={() => actions.openModelPicker(pane)}>Change model</button>
                  <button type="button" className="btn btn-sm" onClick={() => actions.openSettings('routing')}>Set a vision model</button>
                </>
              )}
              {SWITCH_KINDS.has(error.kind) && (
                <button type="button" className="btn btn-sm" onClick={() => actions.openModelPicker(pane)}>Change model</button>
              )}
              {SETUP_KINDS.has(error.kind) && (
                <button type="button" className="btn btn-sm" onClick={() => actions.openSettings('models')}>Open settings</button>
              )}
              {error.kind === 'context' && (
                <button type="button" className="btn btn-sm" onClick={() => void actions.compact(pane)}>Shorten the chat</button>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function Thinking({ item }: { item: Extract<Item, { kind: 'thinking' }> }) {
  const [open, setOpen] = useState(false)
  if (!item.done) {
    return (
      <div className="text-[13.5px] text-muted" aria-live="off">
        <div className="flex items-center gap-2 font-medium">
          <span className="pulse h-1.5 w-1.5 rounded-full bg-accent" aria-hidden /> Thinking
        </div>
        {/* Column-reverse keeps the newest lines in view while the box stays small. */}
        <div className="mt-1 flex max-h-[5.2em] flex-col-reverse overflow-hidden">
          <div className="whitespace-pre-wrap leading-[1.45]">{item.text}</div>
        </div>
      </div>
    )
  }
  return (
    <div className="text-[13.5px] text-muted">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex items-center gap-1.5 rounded py-0.5 hover:text-ink">
        <ChevronRight size={14} className={clsx('transition-transform', open && 'rotate-90')} aria-hidden /> Thought process
      </button>
      {open && <div className="pop mt-1 whitespace-pre-wrap border-l-2 border-line pl-3 leading-[1.5]">{item.text}</div>}
    </div>
  )
}

function Notice({ item }: { item: Extract<Item, { kind: 'notice' }> }) {
  const warning = item.level === 'warning' || item.level === 'error'
  return (
    <div className={clsx('flex items-start gap-2 text-[13.5px]', warning ? 'text-warn' : 'text-muted')}>
      {warning ? <AlertTriangle size={14} className="mt-[3px] shrink-0" aria-hidden /> : <Info size={14} className="mt-[3px] shrink-0" aria-hidden />}
      <span className="[overflow-wrap:anywhere]">{item.text}</span>
    </div>
  )
}

function describeMemory(change: MemoryChange): string {
  const where = change.target === 'user' ? 'about you' : 'notes'
  if (change.action === 'add') return `Saved to memory (${where}): ${change.new}`
  if (change.action === 'update') return `Updated memory (${where}): ${change.new} (was: ${change.old})`
  return `Removed from memory (${where}): ${change.old}`
}

/** A change Jarvis made to its memory, with a way to take it back. */
function MemoryNote({ change }: { change: MemoryChange }) {
  const [undone, setUndone] = useState(Boolean(change.undone))
  const [busy, setBusy] = useState(false)
  const undo = async () => {
    setBusy(true)
    try {
      await api.undoMemoryChange(change.id)
      setUndone(true)
    } catch (error) {
      toast(error instanceof Error ? error.message : String(error), 'error')
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="flex items-start gap-2 text-[13.5px] text-muted">
      <BookmarkCheck size={14} className="mt-[3px] shrink-0" aria-hidden />
      <span className={clsx('[overflow-wrap:anywhere]', undone && 'line-through')}>
        {describeMemory(change)}{change.source === 'review' && ' (from the memory review)'}
      </span>
      {undone ? <span className="shrink-0">Undone</span> : (
        <button type="button" className="shrink-0 rounded px-1 underline hover:text-ink" disabled={busy} onClick={undo}>Undo</button>
      )}
    </div>
  )
}

/** A question from Jarvis: pick an option, pick several, or write an answer. */
function Question({ item }: { item: QuestionItem }) {
  const pane = usePaneId()
  const [picked, setPicked] = useState<string[]>([])
  const [text, setText] = useState('')
  if (item.done) {
    return (
      <div className="text-[13.5px]">
        <div className="flex items-start gap-2 text-ink-2"><CircleHelp size={14} className="mt-[3px] shrink-0 text-muted" aria-hidden /> {item.question}</div>
        <div className="pl-[22px] text-muted">{item.answer ? <>You answered: <span className="text-ink">{item.answer}</span></> : 'No answer.'}</div>
      </div>
    )
  }
  const send = (answer: string) => { if (answer.trim()) actions.answer(item.id, answer.trim(), pane) }
  const toggle = (option: string) => setPicked((current) => (current.includes(option) ? current.filter((value) => value !== option) : [...current, option]))
  return (
    <div role="group" aria-label="Jarvis asks" className="rounded-lg border border-accent/50 bg-accent-soft px-3.5 py-3">
      <div className="flex items-start gap-2 font-medium"><CircleHelp size={16} className="mt-[3px] shrink-0 text-accent" aria-hidden /> {item.question}</div>
      {item.options.length > 0 && (
        <div className="mt-2.5 flex flex-wrap gap-2">
          {item.options.map((option) => item.multiple ? (
            <label key={option} className="btn btn-sm cursor-pointer !h-auto min-h-[26px] !whitespace-normal py-1 text-left">
              <input type="checkbox" checked={picked.includes(option)} onChange={() => toggle(option)} /> {option}
            </label>
          ) : (
            <button key={option} type="button" className="btn btn-sm !h-auto min-h-[26px] !whitespace-normal py-1 text-left" onClick={() => send(option)}>{option}</button>
          ))}
          {item.multiple && <button type="button" className="btn btn-primary btn-sm" disabled={!picked.length} onClick={() => send(picked.join(', '))}>Send choice</button>}
        </div>
      )}
      <form className="mt-2.5 flex gap-2" onSubmit={(event) => { event.preventDefault(); send(text) }}>
        <input className="field !h-8 !text-[13.5px]" placeholder={item.options.length ? 'Or write your own answer' : 'Write your answer'} aria-label="Your answer"
          value={text} onChange={(event) => setText(event.target.value)} />
        <button type="submit" className="btn btn-sm shrink-0 !h-8" disabled={!text.trim()}>Answer</button>
      </form>
    </div>
  )
}

/** The small question before a rewind: what goes, and whether the files go back too. */
function RewindConfirm({ question, action, files, onConfirm, onCancel }: {
  question: string; action: string; files: boolean; onConfirm: (restore: boolean) => void; onCancel: () => void
}) {
  const [restore, setRestore] = useState(true)
  return (
    <div role="group" aria-label={question} className="mt-1.5 rounded-md border border-line bg-surface px-3 py-2 text-[13px]"
      onKeyDown={(event) => { if (event.key === 'Escape') { event.stopPropagation(); onCancel() } }}>
      <p>{question}</p>
      {files && (
        <label className="mt-1.5 flex items-center gap-2 text-ink-2">
          <input type="checkbox" checked={restore} onChange={(event) => setRestore(event.target.checked)} /> Also put back the files Jarvis changed
        </label>
      )}
      <div className="mt-2 flex gap-2">
        <button type="button" autoFocus className="btn btn-primary btn-sm" onClick={() => onConfirm(files && restore)}>{action}</button>
        <button type="button" className="btn btn-sm" onClick={onCancel}>Cancel</button>
      </div>
    </div>
  )
}

const UserMessage = memo(function UserMessage({ entry, filesAfter, idle }: { entry: UserEntry; filesAfter: boolean; idle: boolean }) {
  const text = userText(entry.content)
  const pane = usePaneId()
  const [asking, setAsking] = useState(false)
  const canEdit = idle && entry.messageId !== undefined
  return (
    <div className="group/user flex flex-col items-end">
      <div className="max-w-[min(85%,46rem)] rounded-xl rounded-br-sm bg-sunken px-3.5 py-2.5">
        {entry.content.some((block) => block.type === 'image' || block.type === 'document') && (
          <div className="mb-2 flex flex-wrap items-start gap-2">
            {entry.content.map((block, index) =>
              block.type === 'image' ? (
                <Picture key={index} src={`data:${block.media_type};base64,${block.data}`} alt={block.name ?? 'the attached picture'} height="max-h-40" />
              ) : block.type === 'document' ? (
                <DocumentChip key={index} name={block.name} text={block.text} kind={block.kind} />
              ) : null)}
          </div>
        )}
        {text && <div className="whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</div>}
      </div>
      {!asking && (text || canEdit) && (
        <div className="mt-1 flex h-7 items-center gap-1 text-[12px] text-muted opacity-0 transition-opacity focus-within:opacity-100 group-hover/user:opacity-100">
          {text && <CopyButton text={text} label="Copy message" className="icon-btn !h-6 !w-6" />}
          {canEdit && (
            <button type="button" className="btn btn-ghost btn-sm !h-6 !px-1.5 text-[12px] text-muted"
              onClick={() => setAsking(true)} title="Take this message back to change it">
              <Pencil size={12} aria-hidden /> Edit
            </button>
          )}
        </div>
      )}
      {canEdit && asking && (
        <RewindConfirm question="This removes this message and everything after it." action="Edit" files={filesAfter}
          onCancel={() => setAsking(false)}
          onConfirm={(restore) => { setAsking(false); void actions.rewind(entry.messageId as number, restore, 'edit', pane) }} />
      )}
    </div>
  )
})

/** While a turn runs: moving dots, the time since it started and the tokens so far ("1m 15s · 4.2K tokens"). */
function TurnFooter({ entry, label }: { entry: AssistantEntry; label: string | null }) {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000)
    return () => window.clearInterval(timer)
  }, [])
  const seconds = Math.max(0, Math.floor(now - (entry.startedAt ?? now)))
  const elapsed = seconds >= 60 ? `${Math.floor(seconds / 60)}m ${seconds % 60}s` : `${seconds}s`
  const usage = entry.usage
  const tokens = usage ? usage.input + usage.output + usage.cache_read + usage.cache_write : 0
  return (
    <div className="flex items-center gap-2 text-[13px] text-muted" role="status" aria-label={`Working for ${elapsed}`}>
      <span className="working-dots" aria-hidden><span /><span /><span /></span>
      {label && <span>{label}</span>}
      <span className="tabular-nums">{elapsed}{tokens > 0 && ` · ${compactNumber(tokens)} tokens`}</span>
    </div>
  )
}

/** A message Jarvis sent itself because the chat's goal is not met yet. One quiet line, the full text on request. */
const GoalNote = memo(function GoalNote({ entry }: { entry: UserEntry }) {
  const [open, setOpen] = useState(false)
  const text = userText(entry.content)
  return (
    <div className="text-[13.5px] text-muted">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} title={text}
        className="flex items-center gap-1.5 rounded py-0.5 text-left hover:text-ink">
        <Target size={14} className="shrink-0" aria-hidden /> Goal not met yet. Jarvis continues.
        <ChevronRight size={14} className={clsx('shrink-0 transition-transform', open && 'rotate-90')} aria-hidden />
      </button>
      {open && <div className="pop mt-1 whitespace-pre-wrap pl-5 leading-[1.5] [overflow-wrap:anywhere]">{text}</div>}
    </div>
  )
})

// Characters the speaker drops from Markdown, so they are ignored on both sides when matching.
const IGNORED = /[\s*_~|`]/

/** Find the spoken sentence in the rendered answer. Text in code blocks is never spoken, so it is skipped. */
function findSentence(root: HTMLElement, sentence: string, from: number): { range: Range; start: number } | null {
  const needle = Array.from(sentence).filter((char) => !IGNORED.test(char)).join('')
  if (!needle) return null
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => (node.parentElement?.closest('.prose') && !node.parentElement.closest('pre') ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT),
  })
  let flat = ''
  const places: [Text, number][] = []
  for (let node = walker.nextNode() as Text | null; node; node = walker.nextNode() as Text | null) {
    const text = node.data
    for (let offset = 0; offset < text.length; offset += 1) {
      if (IGNORED.test(text[offset])) continue
      flat += text[offset]
      places.push([node, offset])
    }
  }
  let start = flat.indexOf(needle, from)
  if (start === -1) start = flat.indexOf(needle)
  if (start === -1) return null
  const [startNode, startOffset] = places[start]
  const [endNode, endOffset] = places[start + needle.length - 1]
  const range = document.createRange()
  range.setStart(startNode, startOffset)
  range.setEnd(endNode, endOffset + 1)
  return { range, start }
}

/**
 * In voice mode the answer being spoken is muted and the sentence that sounds now is in the normal colour
 * (CSS Custom Highlight API). When the sentence cannot be found, or the browser lacks the API, nothing is dimmed.
 */
function useSpokenSentence(container: RefObject<HTMLDivElement | null>, sentence: string, active: boolean, entry: AssistantEntry) {
  const cursor = useRef(0)
  useEffect(() => {
    const element = container.current
    const registry = typeof CSS !== 'undefined' ? CSS.highlights : undefined
    if (!element || !active || !sentence || !registry || typeof Highlight === 'undefined') {
      cursor.current = 0
      return
    }
    const found = findSentence(element, sentence, cursor.current)
    if (!found) return
    if (!document.getElementById('jarvis-spoken-style')) {
      const style = document.createElement('style')
      style.id = 'jarvis-spoken-style'
      style.textContent = '::highlight(jarvis-spoken) { color: var(--ink); }'
      document.head.append(style)
    }
    cursor.current = found.start
    registry.set('jarvis-spoken', new Highlight(found.range))
    element.setAttribute('data-voice-reading', '')
    return () => {
      registry.delete('jarvis-spoken')
      element.removeAttribute('data-voice-reading')
    }
  }, [container, sentence, active, entry])
}

const Turn = memo(function Turn({ entry, isLast, canSpeak, hadImage, retryId, filesAfter, idle }: {
  entry: AssistantEntry; isLast: boolean; canSpeak: boolean; hadImage: boolean
  retryId: number | undefined; filesAfter: boolean; idle: boolean // the user message this answer replies to, for "Try again"
}) {
  const [asking, setAsking] = useState(false)
  const voice = useVoice()
  const providers = useStore((state) => state.app?.providers)
  const pane = usePaneId()
  const sessionId = usePane((current) => current.activeId)
  const box = useRef<HTMLDivElement>(null)
  useSpokenSentence(box, voice.sentence, voice.handsFree && isLast && pane === 'main', entry)
  const running = entry.status === 'running'
  const canUndo = isLast && !running && changedFiles(entry)
  const text = turnText(entry)
  const tokens = entry.usage ? entry.usage.input + entry.usage.output + entry.usage.cache_read + entry.usage.cache_write : 0
  const lastItem = entry.items[entry.items.length - 1]
  const waitingForModel = running && (!lastItem || (lastItem.kind === 'tool' && (lastItem.status === 'ok' || lastItem.status === 'error'))
    || lastItem.kind === 'notice' || lastItem.kind === 'memory' || (lastItem.kind === 'question' && lastItem.done))
  return (
    <div ref={box} className="group/turn">
      <div className="space-y-2.5">
        {entry.items.map((item) =>
          item.kind === 'text' ? (
            <div key={item.id} className="space-y-2">
              <Markdown text={item.text} />
              {!running && <FileMentions sessionId={sessionId} text={item.text} />}
            </div>
          )
            : item.kind === 'thinking' ? <Thinking key={item.id} item={item} />
              : item.kind === 'tool' ? (item.name === ASK_USER ? null
                : item.name === 'todo' ? <div key={item.id} className="text-[13px] text-muted">Updated the task list</div>
                  : item.name === 'memory' && item.status === 'ok' ? null // the memory note below says what changed
                  : item.name === 'start_session' ? <SessionCard key={item.id} tool={item} />
                    : <ToolCard key={item.id} tool={item} />)
                : item.kind === 'question' ? <Question key={item.id} item={item} />
                  : item.kind === 'memory' ? <MemoryNote key={item.id} change={item.change} />
                    : <Notice key={item.id} item={item} />)}
        {running && <TurnFooter entry={entry} label={waitingForModel ? (entry.items.length ? 'Working' : 'Starting') : null} />}
        {entry.status === 'cancelled' && (
          <div className="flex items-center gap-2 text-[13.5px] text-muted"><Square size={12} aria-hidden /> Stopped</div>
        )}
        {entry.status === 'error' && entry.error && <ErrorCard error={entry.error} isLast={isLast} hadImage={hadImage} />}
      </div>
      {!running && (text || entry.model || canUndo) && (
        <div className={clsx('mt-1 flex h-7 items-center gap-1 text-[12px] text-muted transition-opacity',
          !isLast && 'opacity-0 focus-within:opacity-100 group-hover/turn:opacity-100')}>
          {text && <CopyButton text={text} label="Copy answer" className="icon-btn !h-6 !w-6" />}
          {text && canSpeak && (
            <button type="button" className={clsx('icon-btn !h-6 !w-6', voice.speakingKey === entry.key && '!text-accent')}
              onClick={() => readAloud(entry.key, text)}
              aria-label={voice.speakingKey === entry.key ? 'Stop reading' : 'Read aloud'} title={voice.speakingKey === entry.key ? 'Stop reading' : 'Read aloud'}>
              {voice.speakingKey === entry.key ? <Square size={13} /> : <Volume2 size={15} />}
            </button>
          )}
          {idle && retryId !== undefined && (
            <button type="button" className="icon-btn !h-6 !w-6" aria-label="Try again" title="Ask again for a new answer"
              onClick={() => (isLast && !filesAfter ? void actions.rewind(retryId, true, 'again', pane) : setAsking(true))}>
              <RotateCcw size={13} />
            </button>
          )}
          {canUndo && (
            <button type="button" className="btn btn-ghost btn-sm !h-6 !px-1.5 text-[12px]" onClick={() => void actions.undo(pane)}
              title="Put back the files Jarvis changed here">
              <Undo2 size={13} aria-hidden /> Undo changes
            </button>
          )}
          <span className="ml-1 truncate">{[entry.modelName ?? modelName(providers, entry.provider, entry.model), tokens > 0 ? `${compactNumber(tokens)} tokens` : ''].filter(Boolean).join(', ')}</span>
        </div>
      )}
      {asking && retryId !== undefined && (
        <RewindConfirm question={isLast ? 'This asks again for a new answer.' : 'This removes the messages after this answer and asks again.'}
          action="Try again" files={filesAfter} onCancel={() => setAsking(false)}
          onConfirm={(restore) => { setAsking(false); void actions.rewind(retryId, restore, 'again', pane) }} />
      )}
    </div>
  )
})

/**
 * Reports from sessions show as one group per run of reports. A run is the report messages with nothing but
 * Jarvis's own answers to them in between, so reports that arrive close together join one group.
 */
function isReportStart(entries: Entry[], index: number): boolean {
  for (let at = index - 1; at >= 0; at -= 1) {
    const entry = entries[at]
    if (entry.role === 'user') return entry.origin !== 'session'
    if (entry.items.some((item) => item.kind === 'text' && item.text.trim())) return true
  }
  return true
}

function reportRun(entries: Entry[], index: number): UserEntry[] {
  const run: UserEntry[] = []
  for (let at = index; at < entries.length; at += 1) {
    const entry = entries[at]
    if (entry.role === 'user') {
      if (entry.origin !== 'session') break
      run.push(entry)
    } else if (entry.items.some((item) => item.kind === 'text' && item.text.trim())) break
  }
  return run
}

/** The stored id of the user's message this answer replies to (a goal note is Jarvis's own, so it is skipped). */
function askedBy(entries: Entry[], index: number): number | undefined {
  for (let at = index - 1; at >= 0; at -= 1) {
    const entry = entries[at]
    if (entry.role === 'user' && (!entry.origin || entry.origin === 'user')) return entry.messageId
  }
  return undefined
}

/** True when an answer from here on changed files that a rewind can put back. */
function filesFrom(entries: Entry[], index: number): boolean {
  return entries.slice(index).some((entry) => entry.role === 'assistant' && entry.checkpoint === true)
}

/** True when the user message just before this answer had a picture. */
function pictureBefore(entries: Entry[], index: number): boolean {
  for (let at = index - 1; at >= 0; at -= 1) {
    const entry = entries[at]
    if (entry.role === 'user') return entry.content.some((block) => block.type === 'image')
  }
  return false
}

export function Transcript({ entries }: { entries: Entry[] }) {
  const idle = !usePane(paneBusy) // edit and try again wait until Jarvis is done
  const capabilities = useStore((state) => state.app?.capabilities)
  const canSpeak = voiceSupport(capabilities).speak
  const scroller = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  const [away, setAway] = useState(false)
  const count = entries.length
  const last = entries[count - 1]
  const live = last?.role === 'assistant' && last.status === 'running'

  function toBottom(smooth = false) {
    const element = scroller.current
    if (element) element.scrollTo({ top: element.scrollHeight, behavior: smooth ? 'smooth' : 'auto' })
  }

  // A new message from the user always brings the view down.
  const lastUserKey = [...entries].reverse().find((entry) => entry.role === 'user' && (!entry.origin || entry.origin === 'user'))?.key
  useEffect(() => {
    stick.current = true
    toBottom() // the scroll handler clears the "jump to latest" control
  }, [lastUserKey])

  // While streaming, follow the text only if the reader has not scrolled up.
  useLayoutEffect(() => {
    if (stick.current) toBottom()
  }, [entries])

  function onScroll() {
    const element = scroller.current
    if (!element) return
    const atBottom = element.scrollHeight - element.scrollTop - element.clientHeight < 72
    stick.current = atBottom
    setAway(!atBottom)
  }

  return (
    <div className="relative min-h-0 flex-1">
      <div ref={scroller} onScroll={onScroll} className="h-full overflow-y-auto" role="log" aria-label="Conversation" tabIndex={-1}>
        <div className="mx-auto w-full max-w-[52rem] space-y-6 px-4 pb-8 pt-6 sm:px-6">
          {entries.map((entry, index) =>
            entry.role === 'user'
              ? (entry.origin === 'goal' ? <GoalNote key={entry.key} entry={entry} />
                : entry.origin === 'session' ? (isReportStart(entries, index) ? <ReportGroup key={entry.key} entries={reportRun(entries, index)} /> : null)
                : <UserMessage key={entry.key} entry={entry} idle={idle} filesAfter={filesFrom(entries, index)} />)
              : <Turn key={entry.key} entry={entry} isLast={index === count - 1} canSpeak={canSpeak} hadImage={pictureBefore(entries, index)}
                idle={idle} retryId={askedBy(entries, index)} filesAfter={filesFrom(entries, index)} />)}
          <PlanCard />
        </div>
      </div>
      {away && (
        <button type="button" onClick={() => { stick.current = true; setAway(false); toBottom(true) }}
          className="btn btn-sm pop absolute bottom-3 left-1/2 -translate-x-1/2 shadow-pop">
          <ArrowDown size={13} aria-hidden /> {live ? 'Jump to latest' : 'Back to the end'}
        </button>
      )}
    </div>
  )
}
