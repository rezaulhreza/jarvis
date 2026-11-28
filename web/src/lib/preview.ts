// Previews: the picture viewer's state, and which files of a chat can be previewed.
// A file is shown only when the server serves it (GET /api/sessions/{id}/file); nothing is guessed.

import { useSyncExternalStore } from 'react'
import { toast } from './store'

interface ViewerState { pictures: string[]; index: number; text: { title: string; body: string; note?: string } | null }
let viewer: ViewerState = { pictures: [], index: 0, text: null }
const listeners = new Set<() => void>()
export function setViewer(patch: Partial<ViewerState>): void {
  viewer = { ...viewer, ...patch }
  for (const listener of listeners) listener()
}
export const useViewer = () => useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener) }, () => viewer)

/** Open a picture full size. The other pictures of the same chat are a step away with the arrow keys. */
export function openPicture(from: HTMLElement): void {
  const scope = from.closest('[data-pane]') ?? document.body
  const images = Array.from(scope.querySelectorAll<HTMLImageElement>('[data-picture] img'))
  const mine = from.querySelector('img') ?? (from as HTMLImageElement)
  const pictures = images.map((image) => image.currentSrc || image.src)
  setViewer({ pictures, index: Math.max(images.indexOf(mine as HTMLImageElement), 0) })
}

/** Show a text: the text of an attached document, or a text file. */
export function openText(title: string, body: string, note?: string): void { setViewer({ text: { title, body, note } }) }

const IMAGE = /\.(png|jpe?g|gif|webp|svg|bmp|avif)$/i
const PDF = /\.pdf$/i
const TEXT = /\.(txt|md|markdown|json|csv|tsv|log|ya?ml|toml|xml|ini|cfg|conf|py|ts|tsx|js|jsx|css|html?|sh|rs|go|java|rb|php|c|h|cpp|swift|kt|sql)$/i
const TEXT_LIMIT = 200_000

export const fileUrl = (sessionId: string, path: string) => `/api/sessions/${sessionId}/file?path=${encodeURIComponent(path)}`
export const isImagePath = (path: string) => IMAGE.test(path)

/** Paths in an answer that could be previewed: in inline code, or written out with a folder. */
export function filePaths(text: string): string[] {
  const found = new Set<string>()
  const add = (raw: string) => {
    const path = raw.trim().replace(/[.,;:)]+$/, '')
    if (path.length < 3 || path.length > 400 || /\s/.test(path) || /^https?:/i.test(path)) return
    if (IMAGE.test(path) || PDF.test(path) || TEXT.test(path)) found.add(path)
  }
  for (const match of text.matchAll(/`([^`\n]+)`/g)) add(match[1])
  for (const match of text.replace(/```[\s\S]*?```/g, ' ').matchAll(/(?:^|[\s(])((?:~|\.{1,2})?\/[^\s`'"()<>]+|[A-Za-z]:\\[^\s`'"()<>]+)/g)) add(match[1])
  return [...found].slice(0, 6)
}

// Whether the server serves a path, asked once per chat and path.
const served = new Map<string, Promise<boolean>>()
export function check(url: string): Promise<boolean> {
  let answer = served.get(url)
  if (!answer) {
    answer = (async () => {
      const controller = new AbortController()
      try {
        const response = await fetch(url, { signal: controller.signal })
        controller.abort() // the headers are enough; the file loads when it is opened
        return response.ok
      } catch { return false }
    })()
    served.set(url, answer)
  }
  return answer
}

export async function openFile(url: string, name: string): Promise<void> {
  if (PDF.test(name)) {
    window.open(url, '_blank', 'noopener') // the browser's own PDF viewer
    return
  }
  try {
    const response = await fetch(url)
    if (!response.ok) throw new Error('missing')
    const text = await response.text()
    openText(name, text.slice(0, TEXT_LIMIT), text.length > TEXT_LIMIT ? 'This shows the start of the file.' : undefined)
  } catch {
    toast('The file is not there any more.', 'error')
  }
}

