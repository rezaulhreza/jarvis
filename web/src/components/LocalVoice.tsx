// The built-in voice in Settings: its state and size on disk, the download, and Unload, Disable and Re-install.

import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import type { VoiceAction } from '../lib/api'
import { actions, fail } from '../lib/store'
import type { LocalVoice } from '../lib/types'

const megabytes = (bytes: number) => `${Math.round(bytes / 1_000_000)} MB`

function summary(voice: LocalVoice): string {
  switch (voice.state) {
    case 'off': return 'Off. Jarvis does not load it.'
    case 'no_extra': return "This install has no voice engine. Run pip install 'jarvis-ai-assistant[voice]', then restart Jarvis."
    case 'downloading': return 'Downloading. You can keep using Jarvis.'
    case 'failed': return 'The download stopped. What has arrived is kept.'
    case 'not_installed': return 'Not downloaded yet.'
    case 'loaded': return 'Ready and loaded in memory.'
    case 'installed': return 'Ready. It loads into memory when you use it.'
  }
}

export function LocalVoiceSettings() {
  const [voice, setVoice] = useState<LocalVoice | null>(null)
  const [working, setWorking] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const seen = useRef('')

  // The rest of the app shows voice controls from the capabilities, so they follow each change of state.
  const show = useCallback((next: LocalVoice) => {
    setVoice(next)
    if (seen.current !== next.state) {
      seen.current = next.state
      void actions.refresh()
    }
  }, [])

  const downloading = voice?.state === 'downloading'
  useEffect(() => {
    let stopped = false
    const read = () => api.localVoice().then((next) => { if (!stopped) show(next) }).catch(() => { /* the offline banner says why */ })
    void read()
    const timer = window.setInterval(read, downloading ? 1000 : 5000)
    return () => { stopped = true; window.clearInterval(timer) }
  }, [downloading, show])

  if (!voice) return null

  async function run(action: VoiceAction) {
    setWorking(true)
    setConfirming(false)
    try { show(await api.localVoiceAction(action)) } catch (error) { fail(error) } finally { setWorking(false) }
  }

  const button = (action: VoiceAction, label: string, primary = false) => (
    <button type="button" className={primary ? 'btn btn-primary' : 'btn'} disabled={working} onClick={() => void run(action)}>{label}</button>
  )
  const { done, total, item } = voice.download
  const percent = total ? Math.floor((done / total) * 100) : 0
  const canReinstall = voice.state !== 'no_extra' && voice.state !== 'downloading' && voice.disk_bytes > 0

  return (
    <div className="rounded-lg border border-line px-3.5 py-3">
      <div className="text-[13.5px] font-medium">Voice on this computer</div>
      <p className="mt-0.5 text-[13.5px] text-ink-2" role="status">{summary(voice)}</p>
      <p className="text-[13px] text-muted">
        {voice.disk_bytes > 0 ? `Uses ${megabytes(voice.disk_bytes)} on disk.` : 'Uses no disk space.'}
      </p>
      {downloading && (
        <div className="mt-2">
          <div className="h-1.5 overflow-hidden rounded-full bg-sunken" role="progressbar" aria-label="Voice download"
            aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
            <div className="h-full bg-accent" style={{ width: `${percent}%` }} />
          </div>
          <p className="mt-1 text-[13px] text-muted">{percent}% of {megabytes(total)}{item ? `. ${item}` : ''}</p>
        </div>
      )}
      {voice.state === 'failed' && <p className="mt-1 text-[13px] text-danger [overflow-wrap:anywhere]">{voice.error}</p>}
      {confirming ? (
        <div className="mt-2.5">
          <p className="mb-2 text-[13px]">This deletes the voice files and downloads them again.</p>
          <div className="flex flex-wrap gap-2">
            {button('reinstall', 'Delete and download')}
            <button type="button" className="btn" onClick={() => setConfirming(false)}>Cancel</button>
          </div>
        </div>
      ) : (
        <div className="mt-2.5 flex flex-wrap gap-2">
          {voice.state === 'off' && button('enable', 'Enable', true)}
          {voice.state === 'not_installed' && button('download', `Download (${megabytes(voice.download_bytes)})`, true)}
          {voice.state === 'failed' && button('download', 'Try again', true)}
          {voice.state === 'loaded' && button('unload', 'Unload')}
          {canReinstall && <button type="button" className="btn" disabled={working} onClick={() => setConfirming(true)}>Re-install</button>}
          {voice.state !== 'off' && voice.state !== 'no_extra' && button('disable', 'Disable')}
        </div>
      )}
    </div>
  )
}
