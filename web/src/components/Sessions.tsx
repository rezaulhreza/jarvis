import { memo, useEffect, useState } from 'react'
import { AlertCircle, Check, ChevronRight, CircleDashed, Loader2 } from 'lucide-react'
import clsx from 'clsx'
import { chatDot, runLabel } from '../lib/format'
import type { ChatDotKind } from '../lib/format'
import { actions, usePane, useStore } from '../lib/store'
import type { RunItem, RunState, ToolItem, UserEntry } from '../lib/types'

// Sessions a chat starts (start_session), the reports they send back, the sub-agent runs of a
// delegate call, and the task list the model keeps.

const DOT: Record<RunState, string> = {
  running: 'bg-muted pulse-slow', waiting: 'bg-warn', done: 'bg-ok', error: 'bg-danger', stopped: 'bg-line-strong',
}

/** The state of a session as a small dot. Its words are the label, for screen readers and on hover. */
export function StateDot({ run, className }: { run: RunState; className?: string }) {
  return <span role="img" aria-label={runLabel(run)} title={runLabel(run)} className={clsx('inline-block h-2 w-2 shrink-0 rounded-full', DOT[run], className)} />
}

const CHAT_DOT: Record<ChatDotKind, { color: string; label: string }> = {
  running: { color: 'bg-muted pulse-slow', label: 'Running' },
  waiting: { color: 'bg-warn', label: 'Needs you' },
  error: { color: 'bg-danger', label: 'Ended with an error' },
  unread: { color: 'bg-accent', label: 'Unread' },
  done: { color: 'bg-ok', label: 'Finished, not opened yet' },
}

/** The dot of a chat or a session in the chat list and on its card (see chatDot). */
export function ChatDot({ kind, className }: { kind: ChatDotKind; className?: string }) {
  const { color, label } = CHAT_DOT[kind]
  return <span role="img" aria-label={label} title={label} className={clsx('inline-block h-2 w-2 shrink-0 rounded-full', color, className)} />
}

/** The first sentence of a task, for the line that introduces a session. */
function firstSentence(text: string): string {
  const flat = text.replace(/\s+/g, ' ').trim()
  const end = flat.search(/[.!?](\s|$)/)
  const sentence = end === -1 ? flat : flat.slice(0, end + 1)
  return sentence.length > 180 ? `${sentence.slice(0, 177).trimEnd()}…` : sentence
}

/**
 * Where the agent started a session: a bold title and one sentence that say what it does, then a card with
 * the session's live state. The card opens the session.
 */
export const SessionCard = memo(function SessionCard({ tool }: { tool: ToolItem }) {
  // A provider that runs Jarvis's tools itself (the Claude subscription) drops the tool's meta, so the id
  // comes from the result text then: "Started the session "…" (id 1a2b3c4d5e6f)".
  const id = tool.meta.session_id ?? tool.output.match(/\(id ([0-9a-f]{8,})\)/)?.[1]
  const session = useStore((state) => (id ? state.known[id] : undefined))
  const shown = useStore((state) => Boolean(id && state.side?.activeId === id))
  useEffect(() => { if (id) void actions.loadSide(id) }, [id])
  const title = session?.title ?? tool.meta.title ?? String(tool.input?.title ?? 'Session')
  const prompt = String(tool.input?.prompt ?? '')
  const failed = tool.status === 'error'
  const run: RunState = failed ? 'error' : session?.run ?? 'running'
  const loading = Boolean(id && !session) // the card shows no state until the session's row is here
  const dot = failed ? 'error' : loading ? null : chatDot(session, run === 'running')
  const status = failed ? tool.output || 'The session did not start.'
    : !id ? 'Starting…'
      : loading ? '\u00a0'
      : run === 'running' ? session?.activity || 'Working…'
        : run === 'waiting' ? 'Waiting for you: open it to answer'
          : run === 'done' ? 'Finished. Its report is in this chat.'
            : run === 'stopped' ? 'Stopped' : 'Ended with an error'
  return (
    <div className="space-y-1.5">
      <div className="text-[14px] leading-[1.55]">
        <span className="font-semibold">{title}</span>
        {prompt && <span className="block text-ink-2">{firstSentence(prompt)}</span>}
      </div>
      <button type="button" disabled={!id} onClick={() => id && void actions.openSide(id)} aria-label={`Open the session ${title}`}
        className={clsx('flex w-full min-w-0 items-center gap-3 rounded-lg border border-line bg-surface px-3 py-2 text-left',
          id && 'hover:border-line-strong', shown && 'border-line-strong')}>
        {dot ? <ChatDot kind={dot} /> : <span className="inline-block h-2 w-2 shrink-0" aria-hidden />}
        <span className="min-w-0 flex-1">
          <span className="block truncate text-[13.5px] font-medium">{title}</span>
          <span className={clsx('block truncate text-[12.5px]', failed ? 'text-danger' : 'text-muted')} aria-live="polite">{status}</span>
        </span>
        {id && <ChevronRight size={15} className="shrink-0 text-muted" aria-hidden />}
      </button>
    </div>
  )
})

// --- reports -------------------------------------------------------------------

interface Report { key: string; id: string | null; title: string; status: RunState; text: string }

const OUTCOME = /^The session ".*" (finished|was stopped by the user|ended with an error)\.\s*/

function reportsOf(entry: UserEntry): Report[] {
  const texts = entry.content.filter((block) => block.type === 'text').map((block) => (block as { text: string }).text)
  return texts.map((text, index) => {
    const match = /<session_report id="([^"]*)" title="([^"]*)">\n?([\s\S]*?)\n?<\/session_report>/.exec(text)
    const ref = entry.reports?.[index]
    const body = (match?.[3] ?? text).trim()
    const outcome = OUTCOME.exec(body)?.[1]
    const status: RunState = ref?.status ?? (outcome === 'was stopped by the user' ? 'stopped' : outcome === 'ended with an error' ? 'error' : 'done')
    return { key: `${entry.key}:${index}`, id: match?.[1] ?? ref?.child_id ?? null, title: match?.[2] ?? ref?.title ?? 'a session', status,
      text: body.replace(OUTCOME, '').trim() }
  })
}

const PREVIEW_LINES = 6

function ReportRow({ report }: { report: Report }) {
  const [open, setOpen] = useState(false)
  const [all, setAll] = useState(false)
  const lines = report.text.split('\n')
  const shown = all ? report.text : lines.slice(0, PREVIEW_LINES).join('\n')
  return (
    <li>
      <div className="flex items-center gap-1.5 py-0.5">
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} aria-label={`Show the message from ${report.title}`}
          className="flex shrink-0 items-center gap-1.5 rounded text-left hover:text-ink">
          <ChevronRight size={13} className={clsx('shrink-0 transition-transform', open && 'rotate-90')} aria-hidden />
          <StateDot run={report.status} />
          <span>Message from nested session</span>
        </button>
        {report.id ? (
          <button type="button" className="min-w-0 truncate font-medium text-ink-2 underline decoration-line-strong underline-offset-2 hover:text-ink"
            onClick={() => void actions.openSide(report.id as string)} title="Open the session">{report.title}</button>
        ) : <span className="min-w-0 truncate font-medium text-ink-2">{report.title}</span>}
      </div>
      {open && (
        <div className="pop ml-[19px] mt-1 rounded-md border border-line bg-surface px-3 py-2 text-[13px] leading-[1.55] text-ink-2">
          <div className="whitespace-pre-wrap [overflow-wrap:anywhere]">{shown || 'The session gave no answer.'}</div>
          {!all && lines.length > PREVIEW_LINES && (
            <button type="button" className="mt-1 text-muted hover:text-ink" onClick={() => setAll(true)} aria-label="Show the whole report">…</button>
          )}
        </div>
      )}
    </li>
  )
}

/** Reports that sessions this chat started sent back, one group for the ones that arrived together. */
export const ReportGroup = memo(function ReportGroup({ entries }: { entries: UserEntry[] }) {
  const [open, setOpen] = useState(false)
  const reports = entries.flatMap(reportsOf)
  return (
    <div className="text-[13.5px] text-muted">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex items-center gap-1.5 rounded py-0.5 hover:text-ink">
        <ChevronRight size={14} className={clsx('shrink-0 transition-transform', open && 'rotate-90')} aria-hidden />
        Received {reports.length} {reports.length === 1 ? 'message' : 'messages'}
      </button>
      {open && <ul className="pop ml-[19px] mt-0.5 space-y-0.5">{reports.map((report) => <ReportRow key={report.key} report={report} />)}</ul>}
    </div>
  )
})

// --- sub-agent runs --------------------------------------------------------------

function RunMark({ status, size = 13 }: { status: RunItem['status']; size?: number }) {
  if (status === 'ok') return <Check size={size} className="shrink-0 text-ok" aria-label="Done" />
  if (status === 'error') return <AlertCircle size={size} className="shrink-0 text-danger" aria-label="Failed" />
  return <Loader2 size={size} className="spin shrink-0 text-accent" aria-label="Running" />
}

/** One sub-agent run: its label and state, opening to the tool calls it made and its report. */
function RunRow({ run }: { run: RunItem }) {
  const [open, setOpen] = useState(false)
  const steps = run.steps.length
  return (
    <li>
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-2 rounded-md py-1 pr-1 text-left text-[13px] hover:bg-sunken">
        <ChevronRight size={13} className={clsx('shrink-0 text-muted transition-transform', open && 'rotate-90')} aria-hidden />
        <span className="min-w-0 flex-1 truncate text-ink-2">{run.label || `Agent ${run.run}`}</span>
        {steps > 0 && <span className="shrink-0 text-[12px] text-muted">{steps} {steps === 1 ? 'step' : 'steps'}</span>}
        <span className="flex h-5 w-5 shrink-0 items-center justify-center"><RunMark status={run.status} /></span>
      </button>
      {open && (
        <div className="pop space-y-1 pb-1.5 pl-[21px]">
          {run.steps.map((step) => (
            <details key={step.id}>
              <summary className="flex cursor-default list-none items-center gap-2 rounded py-0.5 text-[12.5px] hover:bg-sunken">
                <span className="shrink-0 font-medium">{step.name}</span>
                <span className="mono min-w-0 flex-1 truncate text-[12px] text-muted">{step.summary}</span>
                <RunMark status={step.status} size={12} />
              </summary>
              {step.output && (
                <pre className="mono mt-1 max-h-48 overflow-auto whitespace-pre-wrap rounded-md border border-line bg-sunken px-2.5 py-1.5 text-[12px] leading-[1.5] [overflow-wrap:anywhere]">{step.output}</pre>
              )}
            </details>
          ))}
          {!steps && run.status === 'running' && <div className="text-[12.5px] text-muted">Starting…</div>}
          {run.report && (
            <div className="whitespace-pre-wrap rounded-md border border-line px-2.5 py-1.5 text-[12.5px] leading-[1.5] text-ink-2 [overflow-wrap:anywhere]">{run.report}</div>
          )}
        </div>
      )}
    </li>
  )
}

/** The runs of a delegate call, one row each. */
export function RunList({ runs }: { runs: RunItem[] }) {
  return <ul className="pl-[22px]" aria-label="Sub-agent runs">{runs.map((run) => <RunRow key={run.run} run={run} />)}</ul>
}

// --- the task list ---------------------------------------------------------------

/** The task list the model keeps (the todo tool and its todos event), pinned under the latest answer. */
export function PlanCard() {
  const todos = usePane((pane) => pane.todos)
  const [open, setOpen] = useState(true)
  if (!todos.length) return null
  const done = todos.filter((item) => item.status === 'done').length
  const current = todos.find((item) => item.status === 'in_progress')
  return (
    <section aria-label="Task list" className="rounded-lg border border-line bg-surface text-[13.5px]">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 px-3 py-2 text-left">
        <ChevronRight size={14} className={clsx('shrink-0 text-muted transition-transform', open && 'rotate-90')} aria-hidden />
        <span className="font-medium">Tasks</span>
        <span className="text-muted">{done} of {todos.length} done</span>
        {!open && current && <span className="min-w-0 flex-1 truncate text-ink-2">{current.content}</span>}
      </button>
      {open && (
        <ul className="space-y-1 border-t border-line px-3 py-2">
          {todos.map((item, index) => (
            <li key={index} className="flex items-start gap-2.5">
              <span className="mt-[3px] shrink-0">
                {item.status === 'done' ? <Check size={14} className="text-ok" aria-label="Done" />
                  : item.status === 'in_progress' ? <Loader2 size={14} className="spin text-accent" aria-label="In progress" />
                    : <CircleDashed size={14} className="text-muted" aria-label="To do" />}
              </span>
              <span className={clsx('min-w-0 [overflow-wrap:anywhere]', item.status === 'done' && 'text-muted', item.status === 'in_progress' && 'font-medium')}>
                {item.content}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
