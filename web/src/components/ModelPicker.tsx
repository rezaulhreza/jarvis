import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Loader2, Search } from 'lucide-react'
import clsx from 'clsx'
import { api, ApiError } from '../lib/api'
import { compactNumber, KIND_LABELS } from '../lib/format'
import { actions, useStore } from '../lib/store'
import type { ModelRow, ProviderRow } from '../lib/types'
import { Dialog } from './Dialog'

// One empty list while the app loads: a new array on every read would make React render again and again.
const NO_PROVIDERS: ProviderRow[] = []

type Loaded = { models: ModelRow[]; error?: string }
const cache = new Map<string, { at: number; value: Loaded }>()
const CACHE_MS = 60_000

async function load(provider: string): Promise<Loaded> {
  const hit = cache.get(provider)
  if (hit && Date.now() - hit.at < CACHE_MS) return hit.value
  let value: Loaded
  try {
    value = { models: (await api.models(provider)).models }
  } catch (error) {
    value = { models: [], error: error instanceof ApiError ? [error.message, error.hint].filter(Boolean).join(' ') : 'The model list could not be loaded.' }
  }
  cache.set(provider, { at: Date.now(), value })
  return value
}

export function ModelPicker() {
  const providers = useStore((state) => state.app?.providers ?? NO_PROVIDERS)
  const pane = useStore((state) => state.modelPicker) ?? 'main'
  const route = useStore((state) => (state[pane] ?? state.main).route)
  const [query, setQuery] = useState('')
  const [loaded, setLoaded] = useState<Record<string, Loaded>>({})
  const list = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let live = true
    for (const provider of providers.filter((row) => row.ready)) {
      void load(provider.id).then((value) => { if (live) setLoaded((current) => ({ ...current, [provider.id]: value })) })
    }
    return () => { live = false }
  }, [providers])

  const needle = query.trim().toLowerCase()
  const groups = useMemo(() => {
    const out: { kind: string; ready: ProviderRow[]; notReady: ProviderRow[] }[] = []
    for (const kind of ['local', 'subscription', 'api', 'agent']) {
      const rows = providers.filter((row) => row.kind === kind)
      out.push({ kind, ready: rows.filter((row) => row.ready), notReady: rows.filter((row) => !row.ready) })
    }
    return out
  }, [providers])

  function onKey(event: React.KeyboardEvent) {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    const items = Array.from(list.current?.querySelectorAll<HTMLButtonElement>('button[data-model]') ?? [])
    if (!items.length) return
    const index = items.indexOf(document.activeElement as HTMLButtonElement)
    const next = event.key === 'ArrowDown' ? Math.min(index + 1, items.length - 1) : Math.max(index - 1, 0)
    items[index === -1 ? 0 : next]?.focus()
  }

  const anyReady = providers.some((row) => row.ready)

  return (
    <Dialog title="Choose a model" onClose={() => actions.openModelPicker(null)} className="w-[38rem]">
      <div className="flex h-[min(34rem,calc(100dvh-5rem))] flex-col max-sm:h-full" onKeyDown={onKey}>
        <div className="relative shrink-0 border-b border-line p-2">
          <Search size={15} className="pointer-events-none absolute left-5 top-1/2 -translate-y-1/2 text-muted" aria-hidden />
          <input data-autofocus className="field !pl-8" placeholder="Search models" aria-label="Search models"
            value={query} onChange={(event) => setQuery(event.target.value)} />
        </div>
        <div ref={list} className="min-h-0 flex-1 overflow-y-auto p-2">
          {!anyReady && (
            <div className="m-2 rounded-lg border border-line bg-sunken p-3 text-[14px]">
              No model is ready yet. Start a local runtime, sign in to a subscription, or add an API key.
              <button type="button" className="btn btn-sm mt-2" onClick={() => actions.openSettings('models')}>Open settings</button>
            </div>
          )}
          {groups.map((group) => {
            const sections = group.ready.map((provider) => {
              const data = loaded[provider.id]
              const models = (data?.models ?? []).filter((model) =>
                !needle || model.id.toLowerCase().includes(needle) || model.label.toLowerCase().includes(needle) || provider.label.toLowerCase().includes(needle))
              return { provider, data, models }
            }).filter((section) => !needle || section.models.length)
            const notReady = needle ? [] : group.notReady
            if (!sections.length && !notReady.length) return null
            return (
              <section key={group.kind} className="mb-3">
                <h3 className="px-2 pb-1 pt-2 text-[12.5px] font-semibold text-muted">{KIND_LABELS[group.kind]}</h3>
                {sections.map(({ provider, data, models }) => (
                  <div key={provider.id} className="mb-1">
                    <div className="flex items-center gap-2 px-2 py-1 text-[13px]">
                      <span className="h-1.5 w-1.5 rounded-full bg-ok" aria-hidden />
                      <span className="font-medium">{provider.label}</span>
                      <span className="text-muted">{provider.detail}</span>
                      {!data && <Loader2 size={13} className="spin text-muted" aria-label="Loading models" />}
                    </div>
                    {data?.error && <div className="px-2 pb-1 text-[13px] text-danger">{data.error}</div>}
                    {data && !data.error && !models.length && !needle && <div className="px-2 pb-1 text-[13px] text-muted">No models.</div>}
                    {models.map((model) => {
                      const current = route.provider === provider.id && route.model === model.id
                      return (
                        <button key={model.id} type="button" data-model
                          onClick={() => void actions.setRoute(provider.id, model.id, pane)}
                          className={clsx('flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[14px] hover:bg-sunken focus-visible:bg-sunken',
                            current && 'bg-accent-soft')}>
                          <span className="flex h-4 w-4 shrink-0 items-center justify-center text-accent">{current && <Check size={14} />}</span>
                          {/* Another agent app has one model, its own choice: the app's name says enough. */}
                          {provider.kind === 'agent'
                            ? <span className="min-w-0 flex-1 truncate text-[13.5px]">Use {provider.label}</span>
                            : <span className="mono min-w-0 flex-1 truncate text-[13px]">{model.id}</span>}
                          {provider.kind !== 'agent' && model.label && model.label !== model.id && <span className="hidden shrink-0 text-[12.5px] text-muted sm:block">{model.label}</span>}
                          {model.context_window ? <span className="shrink-0 text-[12px] text-muted">{compactNumber(model.context_window)}</span> : null}
                        </button>
                      )
                    })}
                  </div>
                ))}
                {notReady.map((provider) => (
                  <div key={provider.id} className="flex items-start gap-2 px-2 py-1 text-[13px] text-muted">
                    <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-line-strong" aria-hidden />
                    <span className="min-w-0 flex-1">
                      <span className="font-medium text-ink-2">{provider.label}</span> {provider.detail}
                      {provider.hint && <span className="block [overflow-wrap:anywhere]">{provider.hint}</span>}
                    </span>
                    <button type="button" className="btn btn-ghost btn-sm shrink-0" onClick={() => actions.openSettings('models')}>Set up</button>
                  </div>
                ))}
              </section>
            )
          })}
        </div>
      </div>
    </Dialog>
  )
}
