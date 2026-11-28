// The Artifacts pane beside the chat, and the card an artifact shows as in the chat.

import { memo, useEffect, useId, useState } from 'react'
import { ChevronLeft, ChevronRight, Code2, Download, ExternalLink, FileText, Image, Loader2, Network, Table2, AppWindow } from 'lucide-react'
import clsx from 'clsx'
import { artifactOf, artifactUrl, KIND_LABELS, listArtifacts, openArtifact, useArtifactSelection } from '../lib/artifacts'
import type { Artifact, ArtifactKind } from '../lib/artifacts'
import { openInBrowser, parseCsv, saveText } from '../lib/files'
import { toast, useStore } from '../lib/store'
import type { ToolItem } from '../lib/types'
import { Code, Document, Note, PageFrame, Table, ViewSwitch } from './FilePreview'
import { CopyButton } from './Markdown'

const ICONS: Record<ArtifactKind, typeof FileText> = { html: AppWindow, svg: Image, markdown: FileText, mermaid: Network, csv: Table2, code: Code2 }
const SAVE_TYPES: Record<ArtifactKind, string> = { html: 'text/html', svg: 'image/svg+xml', markdown: 'text/markdown', mermaid: 'text/plain', csv: 'text/csv', code: 'text/plain' }

// --- the diagram -------------------------------------------------------------------

let diagrams = 0

/** A Mermaid diagram, drawn by the mermaid library. It loads the first time a diagram is shown. */
function Mermaid({ text }: { text: string }) {
  const [state, setState] = useState<{ svg: string; error: string }>({ svg: '', error: '' })
  const prefix = useId().replace(/[^a-zA-Z0-9]/g, '')
  useEffect(() => {
    let live = true
    import('mermaid').then(async ({ default: mermaid }) => {
      // strict: no script and no click handlers in the diagram; the library cleans the text it draws.
      mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'neutral' })
      const { svg } = await mermaid.render(`${prefix}d${++diagrams}`, text)
      if (live) setState({ svg, error: '' })
    }).catch((problem) => { if (live) setState({ svg: '', error: problem instanceof Error ? problem.message : String(problem) }) })
    return () => { live = false }
  }, [text, prefix])
  if (state.error) return <Note tone="danger">The diagram has a mistake: {state.error}</Note>
  if (!state.svg) return <Note>Drawing the diagram…</Note>
  return (
    <div className="min-h-0 flex-1 overflow-auto bg-white p-4">
      <div className="mx-auto w-fit max-w-full [&_svg]:h-auto [&_svg]:max-w-full" dangerouslySetInnerHTML={{ __html: state.svg }} />
    </div>
  )
}

// --- the pane ----------------------------------------------------------------------

function Body({ artifact, url, text, view }: { artifact: Artifact; url: string; text: string; view: string }) {
  if (view === 'code' || artifact.kind === 'code') {
    const language = artifact.kind === 'code' ? artifact.language : artifact.kind === 'svg' ? 'xml' : artifact.kind === 'html' ? 'xml' : ''
    return <Code text={text} name={artifact.versions[0]?.file ?? ''} language={language || undefined} />
  }
  if (artifact.kind === 'html') return <PageFrame src={url} title={artifact.title} />
  if (artifact.kind === 'svg') {
    return <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto bg-sunken p-4"><img src={url} alt={artifact.title} className="max-h-full max-w-full" /></div>
  }
  if (artifact.kind === 'markdown') return <Document markdown={text} />
  if (artifact.kind === 'mermaid') return <Mermaid text={text} />
  const { rows, more } = parseCsv(text)
  return <Table sheets={[{ name: artifact.title, rows, more }]} />
}

function ArtifactView({ sessionId, initial }: { sessionId: string; initial: { id: string; version: number | null } | null }) {
  const [list, setList] = useState<Artifact[] | null>(null)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState(initial?.id ?? null)
  const [version, setVersion] = useState(initial?.version ?? null)
  const [view, setView] = useState('preview')
  const [content, setContent] = useState<{ url: string; text: string } | null>(null)
  const busy = useStore((state) => Boolean(state.busy[sessionId]))

  useEffect(() => {
    let live = true
    listArtifacts(sessionId).then((found) => { if (live) { setList(found); setError('') } })
      .catch((problem) => { if (live) setError(problem instanceof Error ? problem.message : String(problem)) })
    return () => { live = false }
  }, [sessionId, busy])

  const artifact = list?.find((row) => row.id === picked) ?? list?.[0] ?? null
  const versions = artifact?.versions ?? []
  const shown = versions.find((row) => row.version === version) ?? versions[versions.length - 1]
  const url = artifact && shown ? artifactUrl(sessionId, artifact.id, shown.version) : ''

  useEffect(() => {
    if (!url) return
    let live = true
    fetch(url).then((response) => (response.ok ? response.text() : Promise.reject(new Error('The artifact is not there any more.'))))
      .then((text) => { if (live) setContent({ url, text }) })
      .catch((problem) => { if (live) setError(problem instanceof Error ? problem.message : String(problem)) })
    return () => { live = false }
  }, [url])

  if (error) return <Note tone="danger">{error}</Note>
  if (!list) return <Note>Loading…</Note>
  if (!artifact || !shown) {
    return <Note>This chat has no artifacts yet. When Jarvis makes a page, a diagram, a document or a table for you, it opens here.</Note>
  }
  const text = content?.url === url ? content.text : null
  const position = versions.indexOf(shown)
  const step = (by: number) => setVersion(versions[position + by]?.version ?? shown.version)
  const ext = shown.file.slice(shown.file.lastIndexOf('.'))
  const hasCode = artifact.kind !== 'code'

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="chrome flex h-10 shrink-0 items-center gap-1 border-b border-line px-2">
        {list.length > 1 ? (
          <select className="field !h-7 min-w-0 flex-1 !py-0 !text-[13px]" aria-label="Artifact" value={artifact.id}
            onChange={(event) => { setPicked(event.target.value); setVersion(null); setView('preview') }}>
            {list.map((row) => <option key={row.id} value={row.id}>{row.title}</option>)}
          </select>
        ) : <span className="min-w-0 flex-1 truncate text-[13px] font-medium" title={artifact.title}>{artifact.title}</span>}
        {versions.length > 1 && (
          <div className="flex shrink-0 items-center text-[12px] text-ink-2">
            <button type="button" className="icon-btn !h-7 !w-7" aria-label="Earlier version" disabled={position === 0} onClick={() => step(-1)}><ChevronLeft size={14} /></button>
            <span className="tabular-nums" aria-live="polite">Version {shown.version} of {versions.length}</span>
            <button type="button" className="icon-btn !h-7 !w-7" aria-label="Later version" disabled={position === versions.length - 1} onClick={() => step(1)}><ChevronRight size={14} /></button>
          </div>
        )}
      </div>
      <div className="chrome flex h-9 shrink-0 items-center gap-1 border-b border-line px-2">
        <span className="text-[12px] text-muted">{KIND_LABELS[artifact.kind]}{artifact.kind === 'code' && artifact.language ? ` · ${artifact.language}` : ''}</span>
        <span className="flex-1" />
        {hasCode && <ViewSwitch value={view} onChange={setView} options={[['preview', 'Preview'], ['code', 'Code']]} />}
        <CopyButton text={() => text ?? ''} label="Copy" className="icon-btn !h-7 !w-7" />
        <button type="button" className="icon-btn !h-7 !w-7" aria-label="Save to a file" title="Save to a file" disabled={text === null}
          onClick={() => void saveText(`${artifact.id}${ext}`, text ?? '', SAVE_TYPES[artifact.kind])
            .then((saved) => { if (saved) toast(`Saved ${saved.split(/[\\/]/).pop()}.`) })
            .catch(() => toast('The file could not be saved.', 'error'))}><Download size={14} /></button>
        <button type="button" className="icon-btn !h-7 !w-7" aria-label="Open in the browser" title="Open in the browser"
          onClick={() => openInBrowser(url)}><ExternalLink size={14} /></button>
      </div>
      {text === null ? <Note>Loading…</Note> : <Body artifact={artifact} url={url} text={text} view={view} />}
    </div>
  )
}

/** The Artifacts pane: the chat's artifacts, each with its versions. */
export function ArtifactsPane() {
  const activeId = useStore((state) => state.main.activeId)
  const sideId = useStore((state) => state.side?.activeId ?? null)
  const selection = useArtifactSelection()
  // An artifact from the side chat shows while that chat is open; otherwise the pane follows the open chat.
  const sessionId = selection && (selection.sessionId === activeId || selection.sessionId === sideId) ? selection.sessionId : activeId
  if (!sessionId) return <Note>Open a chat to see its artifacts.</Note>
  const mine = selection?.sessionId === sessionId ? selection : null
  return <ArtifactView key={`${sessionId}:${mine?.revision ?? 0}`} sessionId={sessionId} initial={mine} />
}

// --- the card in the chat ------------------------------------------------------------

/** An artifact in the chat: a card that opens it in the pane. A new one opens there by itself (see store.ts). */
export const ArtifactCard = memo(function ArtifactCard({ tool, sessionId }: { tool: ToolItem; sessionId: string | null }) {
  const { id, version, title, kind } = artifactOf(tool)
  const Icon = ICONS[kind] ?? FileText
  const ready = tool.status === 'ok' && Boolean(sessionId && id)
  const state = tool.status === 'running' ? 'Writing…' : tool.status === 'error' ? 'Not saved' : version ? `Version ${version}` : ''
  return (
    <div className="py-1">
      <button type="button" disabled={!ready} onClick={() => sessionId && openArtifact(sessionId, id, version || null)}
        className={clsx('flex w-full max-w-md items-center gap-3 rounded-lg border bg-surface px-3 py-2.5 text-left',
          tool.status === 'error' ? 'border-danger/40' : 'border-line', ready && 'hover:border-line-strong')}>
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-line bg-sunken text-ink-2">
          {tool.status === 'running' ? <Loader2 size={16} className="spin" aria-hidden /> : <Icon size={16} aria-hidden />}
        </span>
        <span className="min-w-0 flex-1">
          <span className="block truncate text-[13.5px] font-medium">{title}</span>
          <span className="block text-[12px] text-muted">{[KIND_LABELS[kind] ?? 'Artifact', state].filter(Boolean).join(' · ')}</span>
        </span>
        {ready && <span className="shrink-0 text-[12px] text-ink-2">Open</span>}
      </button>
      {tool.status === 'error' && tool.output && <p className="mt-1 text-[12.5px] text-danger">{tool.output}</p>}
    </div>
  )
})
