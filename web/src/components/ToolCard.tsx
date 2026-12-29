import { memo, useEffect, useRef, useState } from 'react'
import { AlertCircle, Check, ChevronRight, Loader2, ShieldQuestion } from 'lucide-react'
import clsx from 'clsx'
import { api } from '../lib/api'
import { duration, toolTitle } from '../lib/format'
import { actions, usePane, usePaneId } from '../lib/store'
import type { ToolImage, ToolItem } from '../lib/types'
import { CopyButton } from './Markdown'
import { ArtifactCard } from './Artifacts'
import { OpenWrittenFile, Picture } from './Preview'
import { RunList } from './Sessions'

function Diff({ text }: { text: string }) {
  return (
    <pre className="mono max-h-96 overflow-auto rounded-md border border-line bg-sunken py-2 text-[12.5px] leading-[1.5]">
      {text.split('\n').map((line, index) => {
        const added = line.startsWith('+') && !line.startsWith('+++')
        const removed = line.startsWith('-') && !line.startsWith('---')
        const meta = line.startsWith('@@') || line.startsWith('+++') || line.startsWith('---')
        return (
          <div
            key={index}
            className={clsx('px-3', meta && 'text-muted')}
            style={added ? { background: 'var(--add)' } : removed ? { background: 'var(--del)' } : undefined}
          >
            {line || ' '}
          </div>
        )
      })}
    </pre>
  )
}

const SUB_AGENTS = new Set(['delegate', 'Agent', 'Task'])
const WRITERS = new Set(['write_file', 'edit_file', 'Write', 'Edit'])
// Files whose preview shows more than the diff does: pictures, pages, Markdown, tables, Word files.
const PREVIEWABLE = /\.(png|jpe?g|gif|webp|svg|html?|md|markdown|csv|tsv|xlsx|docx)$/i

/** Pictures a tool returned, as small thumbnails. One opens full size. */
function Pictures({ images }: { images: ToolImage[] }) {
  const one = images.length === 1
  return (
    <div className="mt-1 flex flex-wrap gap-2 pl-[22px]">
      {images.map((image, index) => (
        <Picture key={index} src={`data:${image.media_type};base64,${image.data}`} alt={one ? 'the picture' : `picture ${index + 1}`}
          height={one ? 'max-h-56' : 'h-24'} />
      ))}
    </div>
  )
}

const RISK_COPY: Record<string, string> = {
  exec: 'Jarvis wants to run this.',
  edit: 'Jarvis wants to change a file.',
  outside: 'Jarvis wants to change something outside the working folder.',
  guarded: 'Jarvis wants to change a file that can control what runs on this computer.',
  connector: 'Jarvis wants to use this connector.',
}

/**
 * The words of the "always" button. The server's key is the tool, a colon, then one program ("Bash:git")
 * or a whole chained command; a tool with no command has no colon. A guarded file is allowed on its own.
 */
function alwaysLabel(tool: ToolItem): string {
  const key = tool.approval?.always ?? ''
  const cut = key.indexOf(':')
  if (cut === -1) return `Always allow ${toolTitle(tool).label}`
  if (tool.approval?.risk === 'guarded') return 'Always allow this file'
  const rest = key.slice(cut + 1).trim()
  return /\s/.test(rest) || !rest ? 'Always allow this command' : `Always allow ${rest}`
}

function Approval({ tool }: { tool: ToolItem }) {
  const allow = useRef<HTMLButtonElement>(null)
  const pane = usePaneId()
  useEffect(() => {
    // Take focus only when it does not interrupt typing.
    const active = document.activeElement
    const typing = active instanceof HTMLTextAreaElement || active instanceof HTMLInputElement ? active.value.length > 0 : false
    if (!typing) allow.current?.focus({ preventScroll: true })
  }, [])
  const decide = (decision: 'once' | 'always' | 'deny') => {
    actions.approve(tool.id, decision, pane)
    // The card is about to go; hand the keyboard back to this chat's message box.
    allow.current?.closest('[data-pane]')?.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message"]')?.focus({ preventScroll: true })
  }
  function onKey(event: React.KeyboardEvent) {
    if (event.metaKey || event.ctrlKey || event.altKey) return
    const key = event.key.toLowerCase()
    if (key === 'y') { event.preventDefault(); decide('once') }
    if (key === 'a') { event.preventDefault(); decide('always') }
    if (key === 'n' || key === 'escape') { event.preventDefault(); event.stopPropagation(); decide('deny') }
  }
  return (
    <div role="group" aria-label="Approval needed" onKeyDown={onKey} className="mt-2 min-w-0 rounded-md border border-warn/40 bg-warn-soft px-3 py-2.5">
      <div className="flex items-center gap-2 text-[13.5px] font-medium">
        <ShieldQuestion size={16} className="text-warn" aria-hidden />
        {RISK_COPY[tool.approval?.risk ?? ''] ?? 'Jarvis needs your approval.'}
      </div>
      <div className="mt-2 flex min-w-0 flex-wrap items-center gap-2">
        <button ref={allow} type="button" className="btn btn-primary btn-sm" onClick={() => decide('once')}>
          Allow once <span className="kbd !border-transparent !bg-transparent !text-current opacity-70">Y</span>
        </button>
        <button type="button" className="btn btn-sm min-w-0 max-w-full" onClick={() => decide('always')} title="Allow this for the rest of the chat">
          <span className="min-w-0 truncate">{alwaysLabel(tool)}</span> <span className="kbd shrink-0">A</span>
        </button>
        <button type="button" className="btn btn-sm" onClick={() => decide('deny')}>
          Deny <span className="kbd">N</span>
        </button>
      </div>
    </div>
  )
}

function StatusIcon({ status }: { status: ToolItem['status'] }) {
  if (status === 'ok') return <Check size={14} className="text-ok" aria-label="Done" />
  if (status === 'error') return <AlertCircle size={14} className="text-danger" aria-label="Failed" />
  if (status === 'waiting') return <ShieldQuestion size={14} className="text-warn" aria-label="Waiting for approval" />
  return <Loader2 size={14} className="spin text-accent" aria-label="Running" />
}

/** One tool call: a row that says what ran, and opens to the arguments, output, diff or image. An artifact is a card. */
export const ToolCard = memo(function ToolCard({ tool }: { tool: ToolItem }) {
  const sessionId = usePane((pane) => pane.activeId)
  return tool.name === 'artifact' ? <ArtifactCard tool={tool} sessionId={sessionId} /> : <ToolRow tool={tool} />
})

const ToolRow = memo(function ToolRow({ tool }: { tool: ToolItem }) {
  const [open, setOpen] = useState(false)
  const waiting = tool.status === 'waiting'
  const expanded = open || waiting
  const { label, summary, detail, plain } = toolTitle(tool)
  const sessionId = usePane((pane) => pane.activeId)
  // A picture Jarvis wrote or edited (an SVG, say) can be opened as a picture, not only read as a diff.
  const writtenPath = tool.status === 'ok' && WRITERS.has(tool.name) ? String(tool.input?.path ?? tool.meta.path ?? '') : ''
  const written = writtenPath && PREVIEWABLE.test(writtenPath) ? writtenPath : ''
  // A sub-agent reports its steps as output; show the last few while it works.
  const agent = SUB_AGENTS.has(tool.name)
  const lines = tool.status === 'running' && tool.output ? tool.output.trimEnd().split('\n') : []
  const tail = agent ? '' : lines.slice(-1).join('')
  const runs = tool.runs ?? []
  const activity = agent && !runs.length ? lines.slice(-10) : [] // a provider's sub-agent has no run view
  const outputBox = useRef<HTMLPreElement>(null)
  const live = tool.status === 'running'

  useEffect(() => {
    // Follow streamed output while the command runs.
    if (expanded && live && outputBox.current) outputBox.current.scrollTop = outputBox.current.scrollHeight
  }, [expanded, live, tool.output])

  const argumentsText = tool.input ? JSON.stringify(tool.input, null, 2) : tool.inputText
  const showArguments = argumentsText && argumentsText !== '{}' && (waiting || argumentsText.replace(/\s/g, '').length > summary.length + 24 || !summary)

  return (
    <div className="relative">
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setOpen(!open)}
        className="group flex w-full items-center gap-2 rounded-md py-1 pr-1 text-left text-[13.5px] hover:bg-sunken"
      >
        <ChevronRight size={14} className={clsx('shrink-0 text-muted transition-transform', expanded && 'rotate-90')} aria-hidden />
        <span className="shrink-0 font-medium">{label}</span>
        <span className={clsx('min-w-0 flex-1 truncate text-ink-2', plain ? 'text-[13.5px]' : 'mono text-[12.5px]')}>{summary}</span>
        {tool.origin === 'provider' && (
          <span className="shrink-0 rounded border border-line px-1.5 text-[11px] text-muted" title="Run by the provider's own app">
            by provider
          </span>
        )}
        {tool.meta.duration_ms !== undefined && <span className="shrink-0 text-[12px] text-muted">{duration(tool.meta.duration_ms)}</span>}
        <span className="flex h-5 w-5 shrink-0 items-center justify-center"><StatusIcon status={tool.status} /></span>
      </button>

      {detail && <div className="mono truncate pl-[22px] text-[12px] text-muted">{detail}</div>}
      {!expanded && tail && <div className="mono truncate pl-[22px] text-[12px] text-muted">{tail}</div>}
      {tool.images.length > 0 && <Pictures images={tool.images} />}
      {runs.length > 0 && <RunList runs={runs} />}
      {!expanded && activity.length > 0 && (
        // What the sub-agents are doing right now: one line per start and per tool call.
        <ul className="space-y-0.5 pl-[22px] text-[12.5px] text-muted" aria-live="off">
          {activity.map((line, index) => (
            <li key={index} className={clsx('truncate', line.startsWith('▸') && 'font-medium text-ink-2')}>{line}</li>
          ))}
        </ul>
      )}

      {expanded && (
        <div className="pop pb-2 pl-[22px]">
          {showArguments && (
            <pre className="mono max-h-64 overflow-auto whitespace-pre-wrap rounded-md border border-line bg-sunken px-3 py-2 text-[12.5px] leading-[1.5] [overflow-wrap:anywhere]">{argumentsText}</pre>
          )}
          {waiting && <Approval tool={tool} />}
          {tool.meta.diff && <div className="mt-2"><Diff text={tool.meta.diff} /></div>}
          {written && sessionId && <OpenWrittenFile sessionId={sessionId} path={written} />}
          {tool.meta.image_path && (
            <a href={api.fileUrl(tool.meta.image_path)} target="_blank" rel="noreferrer" className="mt-2 block">
              <img src={api.fileUrl(tool.meta.image_path)} alt="Generated image" className="max-h-96 rounded-md border border-line" />
            </a>
          )}
          {tool.output && !(tool.meta.diff && tool.status === 'ok') && (
            <div className="relative mt-2">
              <pre
                ref={outputBox}
                className={clsx('mono max-h-80 overflow-auto whitespace-pre-wrap rounded-md border bg-sunken px-3 py-2 pr-9 text-[12.5px] leading-[1.5]',
                  tool.status === 'error' ? 'border-danger/40' : 'border-line')}
              >{tool.output}</pre>
              <div className="absolute right-1 top-1"><CopyButton text={tool.output} label="Copy output" className="icon-btn !h-6 !w-6" /></div>
            </div>
          )}
          {!tool.output && !waiting && tool.status === 'running' && <div className="mt-1 text-[12.5px] text-muted">Running…</div>}
          {tool.approval?.decision === 'deny' && <div className="mt-1 text-[12.5px] text-muted">You declined this.</div>}
        </div>
      )}
    </div>
  )
})
