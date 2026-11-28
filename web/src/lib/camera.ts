// The camera view: a live preview the user opens, and frames taken from it for a message.
// The camera is asked for only when the preview opens, and released when it closes.
// Jarvis gets a picture only when a message is sent; nothing streams while the preview is open.

import { useSyncExternalStore } from 'react'
import type { Block } from './types'

export interface CameraState {
  open: boolean
  stream: MediaStream | null
  error: string | null
}

let state: CameraState = { open: false, stream: null, error: null }
const listeners = new Set<() => void>()
function set(patch: Partial<CameraState>): void {
  state = { ...state, ...patch }
  for (const listener of listeners) listener()
}

export function useCamera(): CameraState {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener) }, () => state)
}
export const getCameraState = () => state

/** Whether this page can ask for a camera at all. */
export const canUseCamera = () => Boolean(navigator.mediaDevices?.getUserMedia)

let video: HTMLVideoElement | null = null
/** The preview registers its video element, so frames can be taken from it. */
export function setCameraVideo(element: HTMLVideoElement | null): void { video = element }

let request = 0

export async function openCamera(): Promise<void> {
  if (state.open) return
  const mine = ++request
  set({ open: true, error: null })
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
    if (mine !== request || !state.open) { // closed while the browser was asking
      stream.getTracks().forEach((track) => track.stop())
      return
    }
    set({ stream })
  } catch (error) {
    if (mine !== request) return
    const name = error instanceof DOMException ? error.name : ''
    set({
      error: name === 'NotAllowedError' || name === 'SecurityError' ? "The camera is blocked for this page. Allow it in the browser's site settings."
        : name === 'NotFoundError' || name === 'OverconstrainedError' ? 'No camera was found.'
          : name === 'NotReadableError' ? 'Another app is using the camera.'
            : 'The camera could not start.',
    })
  }
}

export function closeCamera(): void {
  request += 1
  state.stream?.getTracks().forEach((track) => track.stop())
  set({ open: false, stream: null, error: null })
}

export function toggleCamera(): void {
  if (state.open) closeCamera()
  else void openCamera()
}

const LONG_EDGE = 1024

/** What the camera sees now, as an image block: JPEG, at most 1024 px on the long edge. Null when there is no picture. */
export function captureFrame(): Block | null {
  if (!state.stream || !video || !video.videoWidth || !video.videoHeight) return null
  const scale = Math.min(1, LONG_EDGE / Math.max(video.videoWidth, video.videoHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  const context = canvas.getContext('2d')
  if (!context) return null
  context.drawImage(video, 0, 0, canvas.width, canvas.height) // as the camera sees it, not mirrored like the preview
  const data = canvas.toDataURL('image/jpeg', 0.82).split(',')[1]
  return data ? { type: 'image', media_type: 'image/jpeg', data, name: 'camera.jpg' } : null
}

// The message box of the main chat takes captured frames as attachments.
let onCapture: ((block: Block) => void) | null = null
export function setCaptureTarget(target: ((block: Block) => void) | null): void { onCapture = target }

/** Add what the camera sees to the message being written. */
export function captureToMessage(): boolean {
  const block = captureFrame()
  if (!block || !onCapture) return false
  onCapture(block)
  return true
}
