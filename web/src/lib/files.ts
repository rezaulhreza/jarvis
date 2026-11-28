// What a file preview needs: the kind of file, where its bytes are, and how to read it as text or as data.
// Two sources: a file in a known folder (the Files pane) and a file a chat works with (the chat).

import { api, ApiError } from './api'

export type FileKind = 'image' | 'video' | 'audio' | 'pdf' | 'html' | 'markdown' | 'table' | 'sheet' | 'docx' | 'text'

const KINDS: [RegExp, FileKind][] = [
  [/\.(png|jpe?g|gif|webp|svg|bmp|avif|ico)$/i, 'image'],
  [/\.(mp4|m4v|webm|mov|ogv)$/i, 'video'],
  [/\.(mp3|wav|m4a|aac|ogg|oga|opus|flac)$/i, 'audio'],
  [/\.pdf$/i, 'pdf'],
  [/\.html?$/i, 'html'],
  [/\.(md|markdown|mdx)$/i, 'markdown'],
  [/\.(csv|tsv)$/i, 'table'],
  [/\.(xlsx|xls)$/i, 'sheet'],
  [/\.docx$/i, 'docx'],
]
export const fileKind = (name: string): FileKind => KINDS.find(([pattern]) => pattern.test(name))?.[1] ?? 'text'

const LANGUAGES: Record<string, string> = {
  py: 'python', ts: 'typescript', tsx: 'typescript', js: 'javascript', jsx: 'javascript', mjs: 'javascript', json: 'json',
  rs: 'rust', go: 'go', java: 'java', rb: 'ruby', php: 'php', swift: 'swift', kt: 'kotlin', c: 'c', h: 'c', cpp: 'cpp',
  css: 'css', scss: 'scss', html: 'xml', htm: 'xml', xml: 'xml', svg: 'xml', sh: 'bash', zsh: 'bash', bash: 'bash',
  sql: 'sql', yaml: 'yaml', yml: 'yaml', toml: 'ini', ini: 'ini', md: 'markdown', mmd: 'plaintext', vue: 'xml',
}
export const languageOf = (name: string) => LANGUAGES[name.split('.').pop()?.toLowerCase() ?? ''] ?? 'plaintext'

export interface Sheet { name: string; rows: string[][]; more: boolean }
export type Structured = { kind: 'table'; sheets: Sheet[] } | { kind: 'document'; markdown: string }
export interface TextFile { text: string; truncated: boolean; binary: boolean }

export interface PreviewSource {
  name: string
  /** The bytes, served with their own type. */
  raw: string
  /** A page loads from `raw` (its relative links work) or, when the server sends pages as text, from its text. */
  page: 'src' | 'srcdoc'
  text: () => Promise<TextFile>
  structured: () => Promise<Structured>
}

const TEXT_LIMIT = 512 * 1024

export const fileUrl = (sessionId: string, path: string) => `/api/sessions/${sessionId}/file?path=${encodeURIComponent(path)}`

async function structuredFrom(url: string): Promise<Structured> {
  const response = await fetch(url)
  const body = await response.json().catch(() => ({}))
  if (!response.ok) throw new ApiError(typeof body.detail === 'string' ? body.detail : `The server answered ${response.status}.`, response.status)
  return body as Structured
}

/** The key that names a folder in raw-file addresses: a secret of the server, asked once per folder. */
const keys = new Map<string, Promise<string>>()
export function folderKey(root: string): Promise<string> {
  let key = keys.get(root)
  if (!key) {
    key = api.fileKey(root).then((found) => found.key)
    key.catch(() => keys.delete(root))
    keys.set(root, key)
  }
  return key
}

const rawUrl = (key: string, path: string) => `/api/fs/raw/${key}/${path.split(/[\\/]/).map(encodeURIComponent).join('/')}`

/** A file in a known folder, for the Files pane. */
export function folderSource(root: string, key: string, path: string): PreviewSource {
  return {
    name: path.split(/[\\/]/).pop() || path,
    raw: rawUrl(key, path),
    page: 'src',
    text: async () => { const file = await api.readFile(root, path); return { text: file.text, truncated: file.truncated, binary: file.binary } },
    structured: () => structuredFrom(`/api/fs/preview?root=${encodeURIComponent(root)}&path=${encodeURIComponent(path)}`),
  }
}

/** A file a chat works with: in its folder, or a path the chat named. */
export function chatSource(sessionId: string, path: string): PreviewSource {
  const raw = fileUrl(sessionId, path)
  return {
    name: path.split(/[\\/]/).pop() || path,
    raw,
    page: 'srcdoc', // the chat endpoint sends a page as plain text
    text: async () => {
      const response = await fetch(raw)
      if (!response.ok) throw new ApiError('The file is not there any more.', response.status)
      const text = await response.text()
      return { text: text.slice(0, TEXT_LIMIT), truncated: text.length > TEXT_LIMIT, binary: false }
    },
    structured: () => structuredFrom(`/api/sessions/${sessionId}/preview?path=${encodeURIComponent(path)}`),
  }
}

/** Rows of CSV text, at most `limit`. Quoted fields may hold commas, quotes ("") and line breaks. */
export function parseCsv(text: string, limit = 500, separator = ','): { rows: string[][]; more: boolean } {
  const rows: string[][] = []
  let row: string[] = []
  let field = ''
  let quoted = false
  for (let index = 0; index < text.length; index++) {
    const char = text[index]
    if (quoted) {
      if (char === '"' && text[index + 1] === '"') { field += '"'; index++ }
      else if (char === '"') quoted = false
      else field += char
    } else if (char === '"' && !field) quoted = true
    else if (char === separator) { row.push(field); field = '' }
    else if (char === '\n' || char === '\r') {
      if (char === '\r' && text[index + 1] === '\n') index++
      row.push(field); field = ''
      rows.push(row); row = []
      if (rows.length >= limit) return { rows, more: index < text.length - 1 }
    } else field += char
  }
  if (field || row.length) { row.push(field); rows.push(row) }
  return { rows, more: false }
}

// --- the desktop window ------------------------------------------------------------

type DesktopApi = {
  open_page?: (url: string) => Promise<boolean>
  open_in_browser?: (url: string) => Promise<boolean>
  save_file?: (name: string, text: string) => Promise<string | null>
}
export const desktop = () => (window as unknown as { pywebview?: { api?: DesktopApi } }).pywebview?.api

/** Open an address of this server in the system browser (the desktop window) or a new tab. */
export function openInBrowser(path: string): void {
  const url = new URL(path, window.location.href).href
  const window_ = desktop()
  if (window_?.open_in_browser) void window_.open_in_browser(url)
  else window.open(url, '_blank', 'noopener')
}

/** Save a text under a name: the system's save dialog in the desktop window, a download in a browser. */
export async function saveText(name: string, text: string, type = 'text/plain'): Promise<string | null> {
  const window_ = desktop()
  if (window_?.save_file) return window_.save_file(name, text)
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([text], { type }))
  link.download = name
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  return name
}
