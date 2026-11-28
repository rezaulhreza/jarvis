// Play a WAV that streams in while it is made (the built-in voice). The header gives no true length,
// so the audio is decoded as the bytes arrive: 16-bit PCM samples become small Web Audio buffers,
// scheduled one after the other. The first words sound before the whole sentence has arrived.

export interface Playback {
  done: Promise<void>
  stop(): void
}

interface Format { rate: number; channels: number; bits: number; dataAt: number }

/** Find the format and the start of the samples. Null until enough of the header has arrived. */
function readHeader(bytes: Uint8Array): Format | null {
  if (bytes.length < 12) return null
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let at = 12 // after "RIFF", the size and "WAVE"
  let rate = 0, channels = 0, bits = 0
  while (at + 8 <= bytes.length) {
    const id = String.fromCharCode(bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3])
    const size = view.getUint32(at + 4, true)
    if (id === 'fmt ') {
      if (at + 8 + 16 > bytes.length) return null
      channels = view.getUint16(at + 10, true)
      rate = view.getUint32(at + 12, true)
      bits = view.getUint16(at + 22, true)
      at += 8 + size + (size % 2)
    } else if (id === 'data') {
      return rate && channels && bits === 16 ? { rate, channels, bits, dataAt: at + 8 } : null
    } else {
      at += 8 + size + (size % 2)
    }
  }
  return null
}

/**
 * Play a streamed 16-bit PCM WAV response through `destination`. Stopping ends the sound at once and resolves `done`.
 */
export function playWavStream(response: Response, context: AudioContext, destination: AudioNode): Playback {
  const reader = response.body?.getReader()
  const sources: AudioBufferSourceNode[] = []
  let stopped = false
  let finish: () => void = () => {}
  const done = new Promise<void>((resolve) => { finish = resolve })

  const stop = () => {
    if (stopped) return
    stopped = true
    void reader?.cancel().catch(() => {})
    for (const source of sources) { try { source.stop() } catch { /* not started yet */ } }
    finish()
  }

  void (async () => {
    if (!reader) { finish(); return }
    if (context.state === 'suspended') await context.resume().catch(() => {})
    let pending: Uint8Array = new Uint8Array(0)
    let format: Format | null = null
    let next = 0
    let last: AudioBufferSourceNode | null = null
    try {
      for (;;) {
        const { value, done: ended } = await reader.read()
        if (stopped) return
        if (value) {
          const joined = new Uint8Array(pending.length + value.length)
          joined.set(pending)
          joined.set(value, pending.length)
          pending = joined
        }
        if (!format) {
          format = readHeader(pending)
          if (!format) { if (ended) break; continue }
          pending = pending.slice(format.dataAt)
        }
        const frame = format.channels * 2
        const usable = pending.length - (pending.length % frame)
        // Wait for a little more than a few milliseconds of sound, so the buffers are not tiny.
        if (usable >= frame * Math.round(format.rate * 0.05) || (ended && usable > 0)) {
          const frames = usable / frame
          const buffer = context.createBuffer(format.channels, frames, format.rate)
          const view = new DataView(pending.buffer, pending.byteOffset, usable)
          for (let channel = 0; channel < format.channels; channel += 1) {
            const data = buffer.getChannelData(channel)
            for (let index = 0; index < frames; index += 1) data[index] = view.getInt16(index * frame + channel * 2, true) / 32768
          }
          pending = pending.slice(usable)
          const source = context.createBufferSource()
          source.buffer = buffer
          source.connect(destination)
          next = Math.max(next, context.currentTime + 0.03)
          source.start(next)
          next += buffer.duration
          sources.push(source)
          last = source
        }
        if (ended) break
      }
    } catch { /* the stream broke off: play what arrived */ }
    if (stopped) return
    if (!last) { finish(); return }
    last.onended = () => finish()
  })()

  return { done, stop }
}
