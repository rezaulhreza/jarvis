// The camera preview: a small window the user can drag and place. It shows what the camera sees;
// a picture goes to Jarvis only with a message.

import { useEffect, useRef, useState } from 'react'
import { Camera as CameraIcon, GripHorizontal, X } from 'lucide-react'
import { captureToMessage, closeCamera, setCameraVideo, useCamera } from '../lib/camera'
import { toast } from '../lib/store'
import { useVoice } from '../lib/voice'

const WIDTH = 248
const HEIGHT = 186 + 32 + 44 // video, top bar, bottom bar
const POSITION_KEY = 'jarvis.cameraPosition'

function clamp(point: { x: number; y: number }): { x: number; y: number } {
  return {
    x: Math.min(Math.max(point.x, 8), Math.max(window.innerWidth - WIDTH - 8, 8)),
    y: Math.min(Math.max(point.y, 8), Math.max(window.innerHeight - HEIGHT - 8, 8)),
  }
}

function savedPosition(): { x: number; y: number } {
  try {
    const saved = JSON.parse(localStorage.getItem(POSITION_KEY) ?? 'null') as { x: number; y: number } | null
    if (saved && Number.isFinite(saved.x) && Number.isFinite(saved.y)) return clamp(saved)
  } catch { /* nothing saved, or storage is blocked */ }
  return clamp({ x: window.innerWidth - WIDTH - 24, y: window.innerHeight - HEIGHT - 132 })
}

export function CameraPreview() {
  const camera = useCamera()
  const voice = useVoice()
  const [position, setPosition] = useState(savedPosition)
  const video = useRef<HTMLVideoElement>(null)
  const drag = useRef<{ dx: number; dy: number } | null>(null)

  useEffect(() => {
    const element = video.current
    if (!element) return
    element.srcObject = camera.stream
    setCameraVideo(camera.stream ? element : null)
    return () => setCameraVideo(null)
  }, [camera.stream])

  useEffect(() => {
    const keep = () => setPosition((current) => clamp(current))
    window.addEventListener('resize', keep)
    return () => window.removeEventListener('resize', keep)
  }, [])

  function place(next: { x: number; y: number }) {
    const point = clamp(next)
    setPosition(point)
    try { localStorage.setItem(POSITION_KEY, JSON.stringify(point)) } catch { /* storage is blocked */ }
  }

  function onPointerDown(event: React.PointerEvent<HTMLDivElement>) {
    if ((event.target as HTMLElement).closest('button')) return
    drag.current = { dx: event.clientX - position.x, dy: event.clientY - position.y }
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  function onPointerMove(event: React.PointerEvent<HTMLDivElement>) {
    if (drag.current) place({ x: event.clientX - drag.current.dx, y: event.clientY - drag.current.dy })
  }
  function onKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 64 : 16
    const moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }
    const move = moves[event.key]
    if (!move) return
    event.preventDefault()
    place({ x: position.x + move[0], y: position.y + move[1] })
  }

  if (!camera.open) return null
  return (
    <section aria-label="Camera" className="pop fixed z-40 overflow-hidden rounded-xl border border-line-strong bg-surface shadow-pop"
      style={{ left: position.x, top: position.y, width: WIDTH }}>
      <div role="toolbar" aria-label="Camera. Drag or use the arrow keys to move it." tabIndex={0}
        onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={() => { drag.current = null }} onKeyDown={onKeyDown}
        className="flex h-8 cursor-grab touch-none select-none items-center gap-1.5 border-b border-line pl-2.5 pr-1 text-[12.5px] active:cursor-grabbing">
        <GripHorizontal size={14} className="text-muted" aria-hidden />
        <span className="flex-1 font-medium">Camera</span>
        <button type="button" className="icon-btn !h-6 !w-6" aria-label="Close the camera" title="Close the camera" onClick={closeCamera}><X size={14} /></button>
      </div>
      <div className="relative flex h-[186px] items-center justify-center bg-sunken">
        {camera.error ? <p role="alert" className="px-4 text-center text-[13px] text-ink-2">{camera.error}</p>
          : !camera.stream ? <p className="text-[13px] text-muted">Starting the camera</p> : null}
        {/* Mirrored, like a mirror. Pictures sent to Jarvis are not mirrored. */}
        <video ref={video} autoPlay playsInline muted aria-label="What the camera sees"
          className={camera.stream ? 'h-full w-full -scale-x-100 object-cover' : 'hidden'} />
      </div>
      <div className="flex items-center gap-2 px-2.5 py-2">
        <p className="min-w-0 flex-1 text-[12px] leading-snug text-muted">
          {voice.handsFree ? 'Each message you speak takes a picture.' : 'Jarvis sees a picture only when you send a message.'}
        </p>
        {!voice.handsFree && (
          <button type="button" className="btn btn-sm shrink-0" disabled={!camera.stream} title="Add what the camera sees to your message"
            onClick={() => { if (!captureToMessage()) toast('The camera has no picture yet.') }}>
            <CameraIcon size={13} aria-hidden /> Add
          </button>
        )}
      </div>
    </section>
  )
}
