// Previews: pictures in the chat open full size in one viewer, and files the chat works with open in a
// small preview. A file is shown only when the server serves it (GET /api/sessions/{id}/file); nothing
// is guessed.

import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, FileText, X } from 'lucide-react'
import clsx from 'clsx'
import { fileKind } from '../lib/files'
import { check, fileUrl, filePaths, isImagePath, openChatFile, openPicture, openText, setViewer, useViewer } from '../lib/preview'
import { toast } from '../lib/store'
import { Dialog } from './Dialog'
import { FilePreview } from './FilePreview'
import { Markdown } from './Markdown'

const KIND_LABELS: Record<string, string> = { video: 'Video', audio: 'Audio', pdf: 'PDF', html: 'Page', markdown: 'Markdown', table: 'Table', sheet: 'Excel', docx: 'Word', text: 'Text', image: 'Picture' }

// --- the viewer and the text preview ----------------------------------------------

export function PictureViewer() {
  const state = useViewer()
  const count = state.pictures.length
  if (state.file) {
    return (
      <Dialog key={`file:${state.file.raw}`} title={state.file.name} onClose={() => setViewer({ file: null })} className="w-[min(60rem,calc(100vw-24px))]">
        <div className="flex h-[calc(100dvh-6rem)] flex-col"><FilePreview source={state.file} /></div>
      </Dialog>
    )
  }
  if (state.text) {
    return (
      // Separate keys: going from the text to a picture must open a new dialog, not reuse the closed one.
      <Dialog key="text" title={state.text.title} onClose={() => setViewer({ text: null })} className="w-[min(48rem,calc(100vw-24px))]">
        <div className="flex max-h-[calc(100dvh-5rem)] flex-col">
          {state.text.note && <p className="shrink-0 border-b border-line px-4 py-2 text-[12.5px] text-muted">{state.text.note}</p>}
          {state.text.markdown
            ? <div className="min-h-0 flex-1 overflow-auto px-5 py-4 text-[14px]"><Markdown text={state.text.body} /></div>
            : <pre className="mono min-h-0 flex-1 overflow-auto whitespace-pre-wrap px-4 py-3 text-[12.5px] leading-[1.55] [overflow-wrap:anywhere]">{state.text.body}</pre>}
        </div>
      </Dialog>
    )
  }
  if (!count) return null
  const go = (step: number) => setViewer({ index: (state.index + step + count) % count })
  return (
    <Dialog key="pictures" title={count > 1 ? `Picture ${state.index + 1} of ${count}` : 'Picture'} onClose={() => setViewer({ pictures: [], index: 0 })}
      className="w-[min(72rem,calc(100vw-24px))]">
      <div className="relative flex max-h-[calc(100dvh-5rem)] items-center justify-center bg-sunken p-3" tabIndex={-1} data-autofocus
        onKeyDown={(event) => {
          if (event.key === 'ArrowRight') { event.preventDefault(); go(1) }
          if (event.key === 'ArrowLeft') { event.preventDefault(); go(-1) }
        }}>
        <img src={state.pictures[state.index]} alt="" className="max-h-[calc(100dvh-7rem)] max-w-full object-contain" />
        {count > 1 && (
          <>
            <button type="button" className="icon-btn absolute left-2 top-1/2 -translate-y-1/2 bg-surface" aria-label="Previous picture" onClick={() => go(-1)}><ChevronLeft size={18} /></button>
            <button type="button" className="icon-btn absolute right-2 top-1/2 -translate-y-1/2 bg-surface" aria-label="Next picture" onClick={() => go(1)}><ChevronRight size={18} /></button>
          </>
        )}
      </div>
    </Dialog>
  )
}

// --- pictures in the chat ----------------------------------------------------------

/** A picture that opens full size. Lazy, and never taller than `height`. */
export function Picture({ src, alt, height = 'h-20', className }: { src: string; alt: string; height?: string; className?: string }) {
  return (
    <button type="button" data-picture onClick={(event) => openPicture(event.currentTarget)} aria-label={`Open ${alt} full size`}
      className={clsx('block overflow-hidden rounded-md border border-line hover:border-line-strong', className)}>
      <img src={src} alt={alt} loading="lazy" decoding="async" className={clsx('block w-auto max-w-full object-contain', height)} />
    </button>
  )
}

/** A document attached to a message: its name and type, and a click shows the text the model gets. */
export function DocumentChip({ name, text, kind, onRemove }: { name: string; text: string; kind?: string; onRemove?: () => void }) {
  const type = (kind || name.split('.').pop() || '').toUpperCase()
  return (
    <span className="inline-flex max-w-full items-center gap-1 rounded-md border border-line bg-surface text-[13px]">
      <button type="button" className="flex min-w-0 items-center gap-1.5 py-1 pl-2 pr-1 text-left hover:text-ink"
        onClick={() => openText(name, text, 'This is the text Jarvis gets from the file.', /^(docx|md|markdown)$/i.test(type))}
        title="Show the text Jarvis gets">
        <FileText size={14} className="shrink-0 text-muted" aria-hidden />
        <span className="min-w-0 truncate">{name}</span>
        {type && type.length <= 5 && <span className="shrink-0 text-[11px] text-muted">{type}</span>}
      </button>
      {onRemove && (
        <button type="button" className="icon-btn !h-6 !w-6 shrink-0" aria-label={`Remove ${name}`} onClick={onRemove}><X size={14} /></button>
      )}
    </span>
  )
}

// --- files the answer points at ----------------------------------------------------

/** One file the answer names: a picture, or a chip that opens it. Nothing when the server does not serve it. */
function FileMention({ sessionId, path }: { sessionId: string; path: string }) {
  const url = fileUrl(sessionId, path)
  const image = isImagePath(path)
  const [state, setState] = useState<'checking' | 'yes' | 'no'>(image ? 'yes' : 'checking')
  useEffect(() => {
    if (image) return
    let live = true
    void check(url).then((ok) => { if (live) setState(ok ? 'yes' : 'no') })
    return () => { live = false }
  }, [url, image])
  if (state !== 'yes') return null
  const name = path.split(/[\\/]/).pop() || path
  if (image) {
    return <MaybePicture src={url} alt={name} />
  }
  return (
    <button type="button" onClick={() => openChatFile(sessionId, path)} title={path}
      className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-line bg-surface px-2 py-1 text-[13px] hover:border-line-strong">
      <FileText size={14} className="shrink-0 text-muted" aria-hidden />
      <span className="min-w-0 truncate">{name}</span>
      <span className="shrink-0 text-[11px] text-muted">{KIND_LABELS[fileKind(name)]}</span>
    </button>
  )
}

/** A picture loaded from the server that disappears when the server has no such file. */
function MaybePicture({ src, alt }: { src: string; alt: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) return null
  return (
    <button type="button" data-picture onClick={(event) => openPicture(event.currentTarget)} aria-label={`Open ${alt} full size`}
      className="block overflow-hidden rounded-md border border-line bg-sunken hover:border-line-strong">
      <img src={src} alt={alt} loading="lazy" decoding="async" onError={() => setFailed(true)} className="block max-h-56 w-auto max-w-full object-contain" />
    </button>
  )
}

/** Previews of the files a piece of the answer names. */
export function FileMentions({ sessionId, text }: { sessionId: string | null; text: string }) {
  const paths = sessionId ? filePaths(text) : []
  if (!sessionId || !paths.length) return null
  return <div className="flex flex-wrap items-start gap-2">{paths.map((path) => <FileMention key={path} sessionId={sessionId} path={path} />)}</div>
}

/** "Open preview" for a file Jarvis wrote: a picture full size, anything else in the preview. */
export function OpenWrittenFile({ sessionId, path }: { sessionId: string; path: string }) {
  return (
    <button type="button" className="btn btn-sm mt-2" onClick={(event) => {
      const button = event.currentTarget
      void check(fileUrl(sessionId, path)).then((ok) => {
        if (!ok) { toast('The file is not there any more.', 'error'); return }
        if (isImagePath(path)) setViewer({ pictures: [fileUrl(sessionId, path)], index: 0 })
        else openChatFile(sessionId, path)
        button.blur()
      })
    }}>Open preview</button>
  )
}
