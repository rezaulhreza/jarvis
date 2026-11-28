// The preview of one file: what the browser shows itself (pictures, video, audio, PDF, pages), and what
// Jarvis turns into something to read (Markdown, code, tables, Word files). Used by the Files pane, the
// chat and the Artifacts pane.

import { useEffect, useState } from 'react'
import { ExternalLink } from 'lucide-react'
import clsx from 'clsx'
import { ApiError } from '../lib/api'
import { fileKind, languageOf, openInBrowser } from '../lib/files'
import type { FileKind, PreviewSource, Sheet, Structured, TextFile } from '../lib/files'
import { Markdown } from './Markdown'

const HIGHLIGHT_LIMIT = 200_000 // characters; a longer text shows plain, with line numbers

const message = (problem: unknown) => (problem instanceof ApiError ? problem.message : problem instanceof Error ? problem.message : String(problem))

/** Load once per source. The caller keys the component by the file, so a new file starts with empty state. */
function useLoaded<T>(load: () => Promise<T>): { value: T | null; error: string } {
  const [state, setState] = useState<{ value: T | null; error: string }>({ value: null, error: '' })
  useEffect(() => {
    let live = true
    load().then((value) => { if (live) setState({ value, error: '' }) })
      .catch((problem) => { if (live) setState({ value: null, error: message(problem) }) })
    return () => { live = false }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps -- see above
  return state
}

export function Note({ children, tone = 'muted' }: { children: React.ReactNode; tone?: 'muted' | 'danger' }) {
  return <p className={clsx('px-3 py-2 text-[13px]', tone === 'danger' ? 'text-danger' : 'text-muted')}>{children}</p>
}

/** A two-way switch above a preview: the rendered view or its source. */
export function ViewSwitch({ value, onChange, options }: { value: string; onChange: (value: string) => void; options: [string, string][] }) {
  return (
    <div role="radiogroup" className="inline-flex rounded-md border border-line p-0.5 text-[12px]">
      {options.map(([key, label]) => (
        <button key={key} type="button" role="radio" aria-checked={value === key} onClick={() => onChange(key)}
          className={clsx('rounded px-2 py-0.5', value === key ? 'bg-sunken font-medium' : 'text-ink-2 hover:text-ink')}>{label}</button>
      ))}
    </div>
  )
}

function Bar({ children }: { children: React.ReactNode }) {
  return <div className="chrome flex h-9 shrink-0 items-center gap-2 border-b border-line px-2">{children}</div>
}

// --- what the browser shows itself ---------------------------------------------------

function Media({ kind, src, name }: { kind: 'image' | 'video' | 'audio'; src: string; name: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <div className="px-3 py-3 text-[13px] text-muted">
        <p>This {kind === 'image' ? 'picture' : 'file'} cannot be {kind === 'image' ? 'shown' : 'played'} here.</p>
        <button type="button" className="btn btn-sm mt-2" onClick={() => openInBrowser(src)}><ExternalLink size={13} /> Open in the browser</button>
      </div>
    )
  }
  const fail = () => setFailed(true)
  if (kind === 'audio') {
    return <div className="px-4 py-6"><audio controls preload="metadata" src={src} onError={fail} className="w-full" aria-label={name} /></div>
  }
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto bg-sunken p-3">
      {kind === 'image'
        ? <img src={src} alt={name} onError={fail} className="max-h-full max-w-full object-contain" />
        : <video src={src} controls playsInline preload="metadata" onError={fail} className="max-h-full max-w-full" aria-label={name} />}
    </div>
  )
}

/** A page in a sandbox of its own: scripts run, but the page cannot reach Jarvis, its data or its cookies. */
export function PageFrame({ src, html, title }: { src?: string; html?: string; title: string }) {
  return <iframe src={src} srcDoc={src ? undefined : html} title={title} sandbox="allow-scripts" className="min-h-0 w-full flex-1 border-0 bg-white" />
}

function Page({ source }: { source: PreviewSource }) {
  const [view, setView] = useState('page')
  const text = useLoaded(source.text)
  return (
    <>
      <Bar><ViewSwitch value={view} onChange={setView} options={[['page', 'Page'], ['source', 'Source']]} /></Bar>
      {view === 'page' && source.page === 'src' && <PageFrame src={source.raw} title={source.name} />}
      {view === 'page' && source.page === 'srcdoc' && (text.value ? <PageFrame html={text.value.text} title={source.name} /> : <Loading error={text.error} />)}
      {view === 'source' && (text.value ? <Code text={text.value.text} name={source.name} truncated={text.value.truncated} /> : <Loading error={text.error} />)}
    </>
  )
}

// --- what Jarvis turns into something to read ---------------------------------------------

function Loading({ error }: { error: string }) {
  return error ? <Note tone="danger">{error}</Note> : <Note>Loading…</Note>
}

/** Code and text: highlighted when it is not too long, else plain with line numbers. */
export function Code({ text, name, truncated, language }: { text: string; name: string; truncated?: boolean; language?: string }) {
  const lang = language || languageOf(name)
  const longest = Math.max(2, ...Array.from(text.matchAll(/`+/g), (match) => match[0].length))
  const fence = '`'.repeat(longest + 1)
  return (
    <div className="min-h-0 flex-1 overflow-auto">
      {text.length <= HIGHLIGHT_LIMIT ? (
        <div className="p-3 [&_.codeblock]:my-0 [&_.prose]:max-w-none"><Markdown text={`${fence}${lang}\n${text}\n${fence}`} /></div>
      ) : (
        <pre className="mono bg-sunken py-2 text-[12.5px] leading-[1.55]">
          {text.split('\n').map((line, index) => (
            <div key={index} className="flex">
              <span className="w-12 shrink-0 select-none pr-3 text-right text-muted">{index + 1}</span>
              <span className="whitespace-pre pr-3">{line || ' '}</span>
            </div>
          ))}
        </pre>
      )}
      {truncated && <Note>Only the start of this file is shown.</Note>}
    </div>
  )
}

function Text({ source, kind }: { source: PreviewSource; kind: FileKind }) {
  const [view, setView] = useState('rendered')
  const { value, error } = useLoaded<TextFile>(source.text)
  if (!value) return <Loading error={error} />
  if (value.binary) return <NoPreview source={source} />
  if (kind !== 'markdown') return <Code text={value.text} name={source.name} truncated={value.truncated} />
  return (
    <>
      <Bar><ViewSwitch value={view} onChange={setView} options={[['rendered', 'Preview'], ['source', 'Source']]} /></Bar>
      {view === 'rendered' ? <Document markdown={value.text} /> : <Code text={value.text} name={source.name} truncated={value.truncated} />}
    </>
  )
}

export function Document({ markdown }: { markdown: string }) {
  return <div className="min-h-0 flex-1 overflow-auto px-5 py-4 text-[14px]"><Markdown text={markdown} /></div>
}

/** Rows of a table, with tabs for the sheets of a workbook. The first row is the header. */
export function Table({ sheets }: { sheets: Sheet[] }) {
  const [index, setIndex] = useState(0)
  const sheet = sheets[Math.min(index, sheets.length - 1)]
  if (!sheet) return <Note>This file has no sheets.</Note>
  const [head, ...body] = sheet.rows
  const width = Math.max(0, ...sheet.rows.map((row) => row.length))
  const cells = (row: string[] = []) => Array.from({ length: width }, (_, column) => row[column] ?? '')
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {sheets.length > 1 && (
        <div role="tablist" aria-label="Sheets" className="chrome flex h-9 shrink-0 items-center gap-0.5 overflow-x-auto border-b border-line px-1.5">
          {sheets.map((item, position) => (
            <button key={position} type="button" role="tab" aria-selected={position === index} onClick={() => setIndex(position)}
              className={clsx('shrink-0 rounded-md px-2 py-1 text-[12.5px]', position === index ? 'bg-sunken font-medium' : 'text-ink-2 hover:bg-sunken')}>
              {item.name}
            </button>
          ))}
        </div>
      )}
      <div className="min-h-0 flex-1 overflow-auto">
        {sheet.rows.length ? (
          <table className="border-separate border-spacing-0 text-[12.5px]">
            <thead>
              <tr>
                <th className="sticky left-0 top-0 z-20 border-b border-r border-line bg-surface px-2" />
                {cells(head).map((cell, column) => (
                  <th key={column} scope="col" className="sticky top-0 z-10 max-w-[20rem] truncate border-b border-r border-line bg-surface px-2 py-1 text-left font-medium">{cell}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {body.map((row, number) => (
                <tr key={number} className="hover:bg-sunken">
                  <td className="sticky left-0 border-b border-r border-line bg-surface px-2 py-0.5 text-right tabular-nums text-muted">{number + 2}</td>
                  {cells(row).map((cell, column) => (
                    <td key={column} title={cell.length > 40 ? cell : undefined}
                      className={clsx('max-w-[20rem] truncate border-b border-r border-line px-2 py-0.5', /^-?[\d.,]+%?$/.test(cell) && 'text-right tabular-nums')}>{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        ) : <Note>This sheet is empty.</Note>}
      </div>
      {sheet.more && <p className="shrink-0 border-t border-line px-3 py-1 text-[12px] text-muted">Only the first {sheet.rows.length} rows are shown.</p>}
    </div>
  )
}

function Data({ source }: { source: PreviewSource }) {
  const { value, error } = useLoaded<Structured>(source.structured)
  if (!value) return <Loading error={error} />
  return value.kind === 'table' ? <Table sheets={value.sheets} /> : <Document markdown={value.markdown} />
}

function NoPreview({ source }: { source: PreviewSource }) {
  return (
    <div className="px-3 py-3 text-[13px] text-muted">
      <p>Jarvis has no preview for this type of file.</p>
      <button type="button" className="btn btn-sm mt-2" onClick={() => openInBrowser(source.raw)}><ExternalLink size={13} /> Open in the browser</button>
    </div>
  )
}

/** The preview of one file. Key it by the file so that each file starts fresh. */
export function FilePreview({ source }: { source: PreviewSource }) {
  const kind = fileKind(source.name)
  let body: React.ReactNode
  if (kind === 'image' || kind === 'video' || kind === 'audio') body = <Media kind={kind} src={source.raw} name={source.name} />
  else if (kind === 'pdf') body = <iframe src={source.raw} title={source.name} className="min-h-0 w-full flex-1 border-0 bg-white" />
  else if (kind === 'html') body = <Page source={source} />
  else if (kind === 'table' || kind === 'sheet' || kind === 'docx') body = <Data source={source} />
  else body = <Text source={source} kind={kind} />
  return <div className="flex min-h-0 flex-1 flex-col">{body}</div>
}
