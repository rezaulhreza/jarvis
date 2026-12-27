import { useEffect, useRef } from 'react'
import { X } from 'lucide-react'
import { Toast } from './Toast'

/** A modal built on the native dialog element, which handles focus and Escape. */
export function Dialog({ title, onClose, children, className = '' }: {
  title: string; onClose: () => void; children: React.ReactNode; className?: string
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    if (!dialog.open) dialog.showModal()
    // showModal focuses the first control (Close). Move to the field the dialog is for, when it marks one.
    dialog.querySelector<HTMLElement>('[data-autofocus]')?.focus()
  }, [])
  return (
    <dialog
      ref={ref}
      className={`sheet ${className}`}
      aria-label={title}
      // React also gives a parent the close event of a dialog inside it.
      onClose={(event) => { if (event.target === event.currentTarget) onClose() }}
      onKeyDown={(event) => { if (event.key === 'Escape') event.stopPropagation() }}
      onClick={(event) => { if (event.target === ref.current) ref.current?.close() }}
    >
      <div className="flex h-full max-h-[inherit] flex-col">
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-line pl-4 pr-2">
          <h2 className="text-[15px] font-semibold">{title}</h2>
          <button type="button" className="icon-btn" aria-label="Close" onClick={() => ref.current?.close()}><X size={17} /></button>
        </div>
        <div className="min-h-0 flex-1">{children}</div>
      </div>
      <Toast />
    </dialog>
  )
}
