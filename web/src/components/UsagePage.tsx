// Settings, Usage: what the plans have left, then the tokens and the cost of each AI, model, chat and day.

import { useEffect, useState } from 'react'
import clsx from 'clsx'
import { listedAs, useListedAIs } from '../lib/ais'
import { api } from '../lib/api'
import { compactNumber, count, exactTime, relativeTime, untilTime } from '../lib/format'
import { actions, fail } from '../lib/store'
import type { Amount, Limits, TokenKind, UsageAI, UsageReport, UsageRow } from '../lib/types'
import { AILogo } from './AILogo'

type Measure = 'cost' | 'tokens'
type Split = 'models' | 'chats' | 'days'
const PERIODS = [7, 30, 90, 365]
const HOW = { local: 'on your computer', plan: 'your plan', agent: 'your agent', key: 'your key' }
const KINDS: [TokenKind, string][] = [['input', 'Input'], ['cache_read', 'Read from cache'], ['cache_write', 'Written to cache'], ['output', 'Output']]
// One hue from light to strong: the kinds are parts of one whole, not different things.
const SHADES = [35, 55, 78, 100].map((part) => `color-mix(in srgb, var(--accent) ${part}%, var(--surface))`)

const colour = (slot: number) => (slot < 8 ? `var(--series-${slot + 1})` : 'var(--series-rest)')
const money = (value: number) => (value > 0 && value < 0.01 ? '<$0.01' : `$${value.toLocaleString('en', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`)
const value = (amount: Amount | undefined, measure: Measure) => (measure === 'tokens' ? amount?.tokens : amount?.cost) ?? 0
/** The plus says that some of the tokens have no known price. */
const words = (amount: Amount, measure: Measure) => (measure === 'tokens' ? compactNumber(amount.tokens) : amount.cost === null ? (amount.tokens ? 'No price' : '$0.00') : `${money(amount.cost)}${amount.partly ? '+' : ''}`)
const dayName = (day: string, long = false) => new Date(`${day}T12:00`).toLocaleDateString(undefined, long ? { weekday: 'short', day: 'numeric', month: 'long' } : { day: 'numeric', month: 'short' })

/** The next round number above, for the top of the chart. */
function ceiling(top: number): number {
  if (top <= 0) return 1
  const step = 10 ** Math.floor(Math.log10(top))
  return [1, 2, 2.5, 5, 10].map((part) => part * step).find((round) => round >= top) ?? top
}

function Choice<T extends string | number>({ label, options, value, onChange }: { label: string; options: [T, string][]; value: T; onChange: (value: T) => void }) {
  return (
    <div role="group" aria-label={label} className="inline-flex rounded-lg bg-sunken p-0.5">
      {options.map(([id, name]) => (
        <button key={id} type="button" aria-pressed={value === id} onClick={() => onChange(id)}
          className={clsx('h-7 whitespace-nowrap rounded-md px-2.5 text-[13px]', value === id ? 'bg-surface font-medium shadow-[0_1px_2px_rgb(0_0_0/0.12)]' : 'text-muted hover:text-ink')}>{name}</button>
      ))}
    </div>
  )
}

function Plans({ limits }: { limits: Limits[] }) {
  const list = useListedAIs()
  const shown = limits.filter((item) => item.windows.length)
  if (!shown.length) return null
  return (
    <section className="mb-6 grid gap-2.5 sm:grid-cols-2">
      {shown.map((item) => (
        <div key={item.provider} className="rounded-lg border border-line px-3.5 py-3">
          <div className="flex items-center gap-2.5">
            <AILogo ai={listedAs(list, item.provider)} name={item.label ?? item.provider} size={26} />
            <span className="min-w-0 truncate font-medium">{item.label ?? item.provider}</span>
            {item.at ? <span className="ml-auto shrink-0 text-[12.5px] text-muted" title={exactTime(item.at)}>{relativeTime(item.at) === 'now' ? 'now' : `${relativeTime(item.at)} ago`}</span> : null}
          </div>
          <div className="mt-2.5 space-y-2.5">
            {item.windows.map((window) => {
              const left = Math.max(100 - Math.round(window.used * 100), 0)
              return (
                <div key={window.name} className="text-[13px]">
                  <div className="flex justify-between gap-2"><span>{window.name}</span><span className={clsx('font-medium', left <= 10 && 'text-danger')}>{left}% left</span></div>
                  <span className="my-1 block h-1.5 overflow-hidden rounded-full bg-line" aria-hidden>
                    <span className={clsx('block h-full rounded-full', left <= 10 ? 'bg-danger' : left <= 30 ? 'bg-warn' : 'bg-accent')} style={{ width: `${100 - left}%` }} />
                  </span>
                  {window.resets_at && <span className="text-[12.5px] text-muted" title={exactTime(window.resets_at)}>Resets {untilTime(window.resets_at)}</span>}
                </div>
              )
            })}
          </div>
        </div>
      ))}
    </section>
  )
}

function Chart({ report, measure }: { report: UsageReport; measure: Measure }) {
  const [over, setOver] = useState<number | null>(null)
  const top = ceiling(Math.max(...report.bars.map((bar) => value(bar, measure))))
  const order = [...report.ais].sort((a, b) => a.slot - b.slot)
  const bar = over === null ? null : report.bars[over]
  const axis = (part: number) => (measure === 'tokens' ? compactNumber(part) : part >= 1 || part === 0 ? `$${Number(part.toFixed(2))}` : `$${Number(part.toPrecision(2))}`)
  return (
    <div className="relative">
      <div className="flex h-44 gap-2">
        <div className="relative w-10 shrink-0 text-right text-[12px] text-muted" aria-hidden>
          {[1, 0.5, 0].map((part) => <span key={part} className="absolute right-0 -translate-y-1/2" style={{ top: `${(1 - part) * 100}%` }}>{axis(top * part)}</span>)}
        </div>
        <div className="relative min-w-0 flex-1" onPointerLeave={() => setOver(null)}>
          {[0, 50, 100].map((at) => <span key={at} className="absolute inset-x-0 h-px bg-line" style={{ top: `${at}%` }} aria-hidden />)}
          <div className="absolute inset-0 flex items-stretch" role="img" aria-label={`${measure === 'cost' ? 'Cost' : 'Tokens'} each day. The table below has the same numbers under Day.`}>
            {report.bars.map((item, index) => (
              <div key={item.day} className={clsx('flex min-w-0 flex-1 flex-col justify-end', report.days <= 90 ? 'px-px' : '', over === index && 'bg-sunken')} onPointerEnter={() => setOver(index)}>
                <div className="mx-auto flex w-full max-w-6 flex-col-reverse gap-[2px] overflow-hidden rounded-t" style={{ height: `${(value(item, measure) / top) * 100}%` }}>
                  {order.filter((ai) => value(item.parts[ai.id], measure) > 0).map((ai) => (
                    <span key={ai.id} style={{ background: colour(ai.slot), flex: `${value(item.parts[ai.id], measure)} 0 0` }} />
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="mt-1.5 flex justify-between pl-12 text-[12px] text-muted" aria-hidden>
        <span>{dayName(report.bars[0].day)}</span>
        <span>{dayName(report.bars[Math.floor((report.bars.length - 1) / 2)].day)}</span>
        <span>Today</span>
      </div>
      {bar && over !== null && (
        <div className="pointer-events-none absolute top-0 z-10 w-52 rounded-lg border border-line bg-surface p-2.5 text-[13px] shadow-pop"
          style={over < report.bars.length / 2 ? { left: `calc(3rem + (100% - 3rem) * ${(over + 1) / report.bars.length} + 6px)` } : { right: `calc((100% - 3rem) * ${1 - over / report.bars.length} + 6px)` }}>
          <div className="mb-1 flex justify-between gap-2 font-medium"><span>{dayName(bar.day, true)}</span><span>{words(bar, measure)}</span></div>
          {order.filter((ai) => bar.parts[ai.id]).map((ai) => (
            <div key={ai.id} className="flex items-center gap-2 text-ink-2">
              <span className="h-2.5 w-1 shrink-0 rounded-full" style={{ background: colour(ai.slot) }} />
              <span className="min-w-0 flex-1 truncate">{ai.label}</span><span>{words(bar.parts[ai.id], measure)}</span>
            </div>
          ))}
          {!bar.answers && <span className="text-muted">Nothing used.</span>}
        </div>
      )}
    </div>
  )
}

function Table({ report, measure, split, ais }: { report: UsageReport; measure: Measure; split: Split; ais: Map<string, UsageAI> }) {
  const [all, setAll] = useState(false)
  const rows: UsageRow[] = split === 'days'
    ? [...report.bars].reverse().filter((bar) => bar.answers).map((bar) => ({ ...bar, id: bar.day, title: dayName(bar.day, true), provider: '' }))
    : [...report[split]].sort((a, b) => value(b, measure) - value(a, measure) || b.tokens - a.tokens)
  const whole = value(report.total, measure)
  return (
    <>
      <table className="w-full table-fixed text-left text-[13.5px]">
        <thead className="text-[12.5px] text-muted">
          <tr>
            <th className="py-1.5 pr-3 font-normal">{{ models: 'Model', chats: 'Chat', days: 'Day' }[split]}</th>
            <th className="w-16 py-1.5 text-right font-normal max-sm:hidden">Answers</th>
            <th className="w-20 py-1.5 text-right font-normal">Tokens</th>
            <th className="w-20 py-1.5 text-right font-normal">Cost</th>
            <th className="w-14 py-1.5 text-right font-normal max-sm:hidden">Share</th>
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, all ? undefined : 8).map((row) => {
            const ai = ais.get(row.provider)
            return (
              <tr key={row.id} className="border-t border-line">
                <td className="py-2 pr-3">
                  <span className="flex items-center gap-2.5">
                    {ai && <span className="h-6 w-1 shrink-0 rounded-full" style={{ background: colour(ai.slot) }} aria-hidden />}
                    <span className="min-w-0">
                      {split === 'chats'
                        ? <button type="button" className="block max-w-full truncate text-left hover:underline" onClick={() => { actions.openSettings(null); void actions.open(row.id) }}>{row.title}</button>
                        : <span className="block truncate">{row.title}</span>}
                      {ai && <span className="block truncate text-[12.5px] leading-tight text-muted">{ai.label}</span>}
                    </span>
                  </span>
                </td>
                <td className="py-2 text-right tabular-nums text-ink-2 max-sm:hidden">{row.answers}</td>
                <td className="py-2 text-right tabular-nums text-ink-2">{compactNumber(row.tokens)}</td>
                <td className={clsx('py-2 text-right tabular-nums', row.cost === null ? 'text-muted' : 'font-medium')}>{words(row, 'cost')}</td>
                <td className="py-2 text-right tabular-nums text-muted max-sm:hidden">{whole ? `${Math.round((value(row, measure) / whole) * 100)}%` : ''}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {rows.length > 8 && <button type="button" className="btn btn-ghost btn-sm mt-1" onClick={() => setAll(!all)}>{all ? 'Show fewer' : `Show all ${rows.length}`}</button>}
    </>
  )
}

export function UsagePage() {
  const [limits, setLimits] = useState<Limits[]>([])
  const [days, setDays] = useState(30)
  const [only, setOnly] = useState<string | null>(null)
  const [measure, setMeasure] = useState<Measure>('cost')
  const [split, setSplit] = useState<Split>('models')
  const [report, setReport] = useState<UsageReport | null>(null)
  const list = useListedAIs()

  useEffect(() => { api.usage(true).then((data) => setLimits(data.limits), fail) }, [])
  useEffect(() => {
    let live = true
    api.usageReport(days, only).then((data) => { if (live) setReport(data) }, fail)
    return () => { live = false }
  }, [days, only])

  if (!report) return <div className="text-muted">Loading</div>
  const ais = new Map(report.ais.map((ai) => [ai.id, ai]))
  const { total, kinds } = report
  const kindTotal = KINDS.reduce((sum, [kind]) => sum + kinds[kind][measure], 0)
  const read = kinds.input.tokens + kinds.cache_read.tokens + kinds.cache_write.tokens
  const paid = ([['You paid', report.paid], ['Your plans covered', report.covered], ['Through your agents', report.agents]] as const).filter(([, sum]) => sum !== null)
  const facts: [string, string][] = [
    [measure === 'cost' ? 'Tokens' : 'Cost', words(total, measure === 'cost' ? 'tokens' : 'cost')],
    ['Answers', total.answers.toLocaleString()],
    ['A day', measure === 'cost' ? (total.cost === null ? 'No price' : money(total.cost / report.days)) : compactNumber(Math.round(total.tokens / report.days))],
    ['Read from cache', read ? `${Math.round((kinds.cache_read.tokens / read) * 100)}%` : '0%'],
  ]

  return (
    <>
      <Plans limits={limits} />
      <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
        <Choice label="Period" options={PERIODS.map((period) => [period, period === 365 ? 'Year' : `${period} days`])} value={days} onChange={setDays} />
        <Choice label="Measure" options={[['cost', 'Cost'], ['tokens', 'Tokens']]} value={measure} onChange={setMeasure} />
      </div>
      {!report.ais.length ? <p className="py-8 text-center text-muted">Nothing used in these days.</p> : (
        <>
          <div className="mb-5 flex flex-wrap items-end justify-between gap-x-8 gap-y-3">
            <div>
              <div className="text-[32px] font-semibold leading-none tracking-tight">{words(total, measure)}</div>
              <div className="mt-1.5 text-[13.5px] text-muted">{measure === 'tokens' ? 'tokens' : report.estimated ? 'estimated at API prices' : 'cost'}{only ? `, ${ais.get(only)?.label ?? only}` : ''}</div>
            </div>
            {measure === 'cost' && paid.length > 0 && (
              <dl className="flex gap-6">
                {paid.map(([name, sum]) => <div key={name}><dt className="text-[13px] text-muted">{name}</dt><dd className="text-[17px] font-semibold tabular-nums">{money(sum ?? 0)}</dd></div>)}
              </dl>
            )}
          </div>
          <Chart report={report} measure={measure} />
          <ul className="mt-5 divide-y divide-line border-y border-line">
            {report.ais.map((ai) => (
              <li key={ai.id}>
                <button type="button" aria-pressed={only === ai.id} title={only === ai.id ? 'Show every AI' : `Show only ${ai.label}`} onClick={() => setOnly(only === ai.id ? null : ai.id)}
                  className={clsx('flex w-full items-center gap-3 px-1 py-2 text-left hover:bg-sunken', only && only !== ai.id && 'opacity-50')}>
                  <span className="h-7 w-1 shrink-0 rounded-full" style={{ background: colour(ai.slot) }} aria-hidden />
                  <AILogo ai={listedAs(list, ai.id)} name={ai.label} size={28} />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate font-medium leading-tight">{ai.label}</span>
                    <span className="block truncate text-[12.5px] leading-tight text-muted">{HOW[ai.how]}, {count(ai.answers, 'answer')}</span>
                  </span>
                  <span className={clsx('shrink-0 tabular-nums', measure === 'cost' && ai.cost === null ? 'text-muted' : 'font-medium')}>{ai.how === 'local' && measure === 'cost' ? 'Free' : words(ai, measure)}</span>
                </button>
              </li>
            ))}
          </ul>
          <dl className="my-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
            {facts.map(([name, text]) => <div key={name}><dt className="text-[13px] text-muted">{name}</dt><dd className="text-[17px] font-semibold tabular-nums">{text}</dd></div>)}
          </dl>
          {kindTotal > 0 && (
            <section className="mb-7">
              <h3 className="mb-2.5 text-[15px] font-semibold">{measure === 'cost' ? 'What the cost was for' : 'What the tokens were for'}</h3>
              <div className="flex h-3 gap-[2px] overflow-hidden rounded" aria-hidden>
                {KINDS.map(([kind], index) => kinds[kind][measure] > 0 && <span key={kind} style={{ background: SHADES[index], flex: `${kinds[kind][measure]} 0 0` }} />)}
              </div>
              <dl className="mt-2.5 grid gap-x-6 gap-y-1 text-[13.5px] sm:grid-cols-2">
                {KINDS.map(([kind, name], index) => (
                  <div key={kind} className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-sm" style={{ background: SHADES[index] }} aria-hidden />
                    <dt className="flex-1 text-ink-2">{name}</dt><dd className="tabular-nums">{measure === 'cost' ? money(kinds[kind].cost) : compactNumber(kinds[kind].tokens)}</dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-[15px] font-semibold">Breakdown</h3>
            <Choice label="Split by" options={[['models', 'Model'], ['chats', 'Chat'], ['days', 'Day']]} value={split} onChange={setSplit} />
          </div>
          <Table key={split} report={report} measure={measure} split={split} ais={ais} />
          <p className="mt-4 text-[13px] text-muted">
            From the chats on this computer. A deleted chat is not counted.
            {report.estimated && report.prices_at ? ` Costs an AI does not report are estimates from public API prices, read ${relativeTime(report.prices_at) === 'now' ? 'just now' : `${relativeTime(report.prices_at)} ago`}.` : ''}
            {!report.prices_at && ' The public price list did not load, so some costs are missing.'}
            {total.partly && report.prices_at ? ' Some models have no public price.' : ''}
          </p>
        </>
      )}
    </>
  )
}
