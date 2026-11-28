import { useEffect, useRef } from 'react'
import { Check } from 'lucide-react'
import clsx from 'clsx'

export interface MenuOption { value: string; label: string; detail?: string; risky?: boolean }

/** A small pop-up list that opens above its button. Arrow keys move, Enter picks, Escape closes. */
export function Menu({ open, onOpen, options, value, onPick, label, children, align = 'right', below = false }: {
  open: boolean; onOpen: (open: boolean) => void; options: MenuOption[]; value: string
  onPick: (value: string) => void; label: string; children: React.ReactNode; align?: 'left' | 'right'; below?: boolean
}) {
  const root = useRef<HTMLDivElement>(null)
  const list = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const items = list.current?.querySelectorAll<HTMLButtonElement>('[role="menuitemradio"]')
    const current = Array.from(items ?? []).find((item) => item.getAttribute('aria-checked') === 'true') ?? items?.[0]
    current?.focus()
    const outside = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) onOpen(false) }
    document.addEventListener('pointerdown', outside)
    return () => document.removeEventListener('pointerdown', outside)
  }, [open, onOpen])

  function onKey(event: React.KeyboardEvent) {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      onOpen(false)
      root.current?.querySelector<HTMLButtonElement>('button[aria-haspopup]')?.focus()
      return
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    const items = Array.from(list.current?.querySelectorAll<HTMLButtonElement>('[role="menuitemradio"]') ?? [])
    const index = items.indexOf(document.activeElement as HTMLButtonElement)
    const next = event.key === 'ArrowDown' ? (index + 1) % items.length : (index - 1 + items.length) % items.length
    items[next]?.focus()
  }

  return (
    <div ref={root} className="relative" onKeyDown={open ? onKey : undefined}>
      <button type="button" aria-haspopup="menu" aria-expanded={open} aria-label={label} title={label}
        className="btn btn-ghost btn-sm max-w-full !px-2 text-ink-2" onClick={() => onOpen(!open)}>
        {children}
      </button>
      {open && (
        <div ref={list} role="menu" aria-label={label}
          className={clsx('pop absolute z-30 w-72 max-w-[calc(100vw-2rem)] rounded-lg border border-line bg-surface p-1 shadow-pop',
            below ? 'top-full mt-1' : 'bottom-full mb-2',
            align === 'right' ? 'right-0' : 'left-0')}>
          {options.map((option) => (
            <button key={option.value} type="button" role="menuitemradio" aria-checked={option.value === value}
              onClick={() => { onPick(option.value); onOpen(false) }}
              className="flex w-full items-start gap-2 rounded-md px-2.5 py-1.5 text-left hover:bg-sunken focus-visible:bg-sunken">
              <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center text-accent">
                {option.value === value && <Check size={14} />}
              </span>
              <span className="min-w-0">
                <span className={clsx('block text-[13.5px] font-medium', option.risky && 'text-warn')}>{option.label}</span>
                {option.detail && <span className="block text-[12.5px] leading-snug text-muted">{option.detail}</span>}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
