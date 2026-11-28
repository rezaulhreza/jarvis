import { useEffect, useState } from 'react'

export type Theme = 'system' | 'light' | 'dark'
const ORDER: Theme[] = ['system', 'light', 'dark']

function read(): Theme {
  try {
    const saved = localStorage.getItem('jarvis.theme')
    return saved === 'light' || saved === 'dark' ? saved : 'system'
  } catch {
    return 'system'
  }
}

/** The theme follows the system until the user picks light or dark. */
export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(read)
  useEffect(() => {
    const root = document.documentElement
    if (theme === 'system') delete root.dataset.theme
    else root.dataset.theme = theme
    try {
      if (theme === 'system') localStorage.removeItem('jarvis.theme')
      else localStorage.setItem('jarvis.theme', theme)
    } catch { /* storage is blocked; the theme still applies for this visit */ }
  }, [theme])
  return [theme, () => setTheme(ORDER[(ORDER.indexOf(theme) + 1) % ORDER.length])]
}
