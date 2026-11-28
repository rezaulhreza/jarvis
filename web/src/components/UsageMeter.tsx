// The context meter in the message box, and the small popover it opens: how full the chat is, the tokens
// it used, the subscription's usage limits, and what the chat cost when the provider bills by the token.

import { useEffect, useRef, useState } from 'react'
import clsx from 'clsx'
import { compactNumber, exactTime, untilTime } from '../lib/format'
import { usePane, useStore } from '../lib/store'
import type { AssistantEntry, Billing, Usage } from '../lib/types'

/** US dollars, with more places for the small amounts of one answer. */
function money(value: number): string {
  return `$${value >= 0.01 || value === 0 ? value.toFixed(2) : value.toFixed(4)}`
}

/** Tokens and cost of the chat: the saved totals, or the answers in view when the server sent none. */
function chatTotals(saved: Usage | null | undefined, entries: { role: string }[]): Usage | null {
  if (saved) return saved
  const answers = entries.filter((entry): entry is AssistantEntry => entry.role === 'assistant' && Boolean((entry as AssistantEntry).usage))
  if (!answers.length) return null
  const sum: Usage = { input: 0, output: 0, cache_read: 0, cache_write: 0, cost_usd: null, billing: null }
  for (const answer of answers) {
    const usage = answer.usage as Usage
    sum.input += usage.input
    sum.output += usage.output
    sum.cache_read += usage.cache_read
    sum.cache_write += usage.cache_write
  }
  return sum
}

function Bar({ share, warn }: { share: number; warn?: boolean }) {
  return (
    <span className="block h-1 w-full overflow-hidden rounded-full bg-line" aria-hidden>
      <span className={clsx('block h-full rounded-full', { danger: 'bg-danger', warn: 'bg-warn', accent: 'bg-accent' }[tone(share, warn)])}
        style={{ width: `${Math.max(Math.min(share, 1) * 100, 2)}%` }} />
    </span>
  )
}

function tone(share: number, warn?: boolean) {
  return share >= 0.9 && warn ? 'danger' : share > 0.8 ? 'warn' : 'accent'
}

/** How full the context is, as a ring that fills clockwise from the top. */
function Ring({ share }: { share: number }) {
  const radius = 6
  const length = 2 * Math.PI * radius
  const filled = Math.max(Math.min(share, 1), 0.02) * length
  const colour = { danger: 'text-danger', warn: 'text-warn', accent: 'text-accent' }[tone(share, true)]
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" className="block shrink-0 -rotate-90" aria-hidden>
      <circle cx="8" cy="8" r={radius} fill="none" strokeWidth="2" className="stroke-line" />
      <circle cx="8" cy="8" r={radius} fill="none" strokeWidth="2" strokeLinecap="round" stroke="currentColor"
        className={colour} strokeDasharray={`${filled} ${length}`} />
    </svg>
  )
}

export function UsageMeter() {
  const context = usePane((pane) => pane.context)
  const provider = usePane((pane) => pane.route.provider)
  const entries = usePane((pane) => pane.entries)
  const saved = usePane((pane, state) => (pane.activeId ? state.known[pane.activeId]?.totals : null))
  const row = useStore((state) => state.app?.providers.find((item) => item.id === provider))
  const limits = useStore((state) => (provider ? state.limits[provider] : undefined))
  const [open, setOpen] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    panel.current?.focus()
    const outside = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) setOpen(false) }
    document.addEventListener('pointerdown', outside)
    return () => document.removeEventListener('pointerdown', outside)
  }, [open])

  const totals = chatTotals(saved, entries)
  if (!context?.used && !totals) return null

  const share = context?.used && context.window ? Math.min(context.used / context.window, 1) : null
  const label = context?.used
    ? (context.window ? `${compactNumber(context.used)} of ${compactNumber(context.window)} tokens of context used` : `${compactNumber(context.used)} tokens of context used`)
    : 'Usage of this chat'
  const lastAnswer = [...entries].reverse().find((entry): entry is AssistantEntry => entry.role === 'assistant' && Boolean((entry as AssistantEntry).usage))?.usage
  const kind = row?.kind
  const billing: Billing | null | undefined = totals?.billing ?? lastAnswer?.billing

  function close() {
    setOpen(false)
    button.current?.focus()
  }

  return (
    // Not positioned itself: the popover lines up with the message box, so it fits a narrow window.
    <div ref={root} onKeyDown={(event) => { if (open && event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close() } }}>
      <button ref={button} type="button" aria-haspopup="dialog" aria-expanded={open} aria-label={`${label}. Show usage`} title={label}
        onClick={() => setOpen(!open)} className="flex h-8 items-center gap-1.5 rounded-md px-1.5 text-[12px] text-muted hover:bg-sunken hover:text-ink">
        {share !== null && <Ring share={share} />}
        <span className="mono whitespace-nowrap">{share !== null ? `${Math.round(share * 100)}%` : context?.used ? compactNumber(context.used) : 'Usage'}</span>
      </button>

      {open && (
        <div ref={panel} role="dialog" aria-label="Usage" tabIndex={-1}
          className="pop absolute bottom-full right-0 z-30 mb-2 w-[19rem] max-w-[calc(100vw-2rem)] space-y-3 rounded-lg border border-line bg-surface p-3 text-[13px] shadow-pop outline-none">
          {context?.used ? (
            <section>
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-medium">Context</span>
                <span className="text-muted">{share !== null ? `${Math.round(share * 100)}% full` : `${compactNumber(context.used)} tokens`}</span>
              </div>
              {share !== null && <div className="mt-1.5"><Bar share={share} /></div>}
              {context.window ? <p className="mt-1 text-[12.5px] text-muted">{compactNumber(context.used)} of {compactNumber(context.window)} tokens</p> : null}
            </section>
          ) : null}

          {totals && (
            <section>
              <div className="font-medium">This chat</div>
              <p className="text-[12.5px] text-muted">{compactNumber(totals.input + totals.cache_read + totals.cache_write)} tokens in, {compactNumber(totals.output)} out</p>
            </section>
          )}

          {kind === 'subscription' && (
            <section>
              <div className="font-medium">{row?.label ?? 'Subscription'} limits</div>
              {limits?.windows.length ? (
                <ul className="mt-1.5 space-y-2">
                  {limits.windows.map((window) => {
                    const used = Math.min(Math.round(window.used * 100), 100)
                    return (
                      <li key={window.name}>
                        <div className="flex items-baseline justify-between gap-2 text-[12.5px]">
                          <span>{window.name}</span>
                          <span className="text-muted">{used}% used, {100 - used}% left</span>
                        </div>
                        <div className="mt-1"><Bar share={window.used} warn /></div>
                        {window.resets_at && (
                          <p className="mt-0.5 text-[12px] text-muted" title={exactTime(window.resets_at)}>Resets {untilTime(window.resets_at)}</p>
                        )}
                      </li>
                    )
                  })}
                </ul>
              ) : <p className="text-[12.5px] text-muted">Limits show after the first answer.</p>}
              <p className="mt-1.5 text-[12.5px] text-muted">Your subscription covers the cost.</p>
            </section>
          )}

          {kind === 'local' || billing === 'free' ? (
            <p className="text-[12.5px] text-muted">Runs on this computer and costs nothing.</p>
          ) : typeof totals?.cost_usd === 'number' ? (
            // Only a price the provider or the settings gave; nothing is shown when there is none.
            <section>
              <div className="flex items-baseline justify-between gap-2"><span className="font-medium">Cost of this chat</span><span>{money(totals.cost_usd)}</span></div>
              {typeof lastAnswer?.cost_usd === 'number' && (
                <div className="flex items-baseline justify-between gap-2 text-[12.5px] text-muted"><span>Last answer</span><span>{money(lastAnswer.cost_usd)}</span></div>
              )}
            </section>
          ) : null}
        </div>
      )}
    </div>
  )
}
