import { X } from 'lucide-react'
import clsx from 'clsx'
import { actions, useStore } from '../lib/store'

/**
 * The short message after an action. A modal dialog puts the rest of the page under it and makes it inert,
 * so an open dialog renders its own copy (see Dialog) and the app renders this one only when none is open.
 */
export function Toast() {
  const toast = useStore((state) => state.toast)
  if (!toast) return null
  return (
    <div role={toast.level === 'error' ? 'alert' : 'status'}
      className={clsx('pop fixed bottom-24 left-1/2 z-50 flex max-w-[min(34rem,calc(100vw-2rem))] -translate-x-1/2 items-start gap-2 rounded-lg border bg-surface px-3 py-2 text-[14px] shadow-pop',
        toast.level === 'error' ? 'border-danger/50' : 'border-line')}>
      <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{toast.text}</span>
      <button type="button" className="icon-btn !h-6 !w-6 shrink-0" aria-label="Dismiss" onClick={() => actions.dismissToast()}><X size={14} /></button>
    </div>
  )
}
