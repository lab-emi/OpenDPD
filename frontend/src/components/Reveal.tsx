import Box, { type BoxProps } from '@mui/material/Box'
import { useEffect, useRef } from 'react'

/** Height of the fixed top bar plus a margin; less than this and the first line is covered. */
const TOP = 72

/**
 * Shows the outcome of an action that may appear off screen: when `on` changes to a new value, the outcome scrolls into view (unless its
 * beginning is already on screen) and takes the focus, so a keyboard or screen-reader user continues there. It must stay mounted while there is
 * no outcome; what is already there on the first render (a restored result) does not take the focus.
 */
export function Reveal({ on, children, ...props }: { on: unknown } & Omit<BoxProps, 'ref' | 'tabIndex'>) {
  const ref = useRef<HTMLDivElement>(null)
  const shown = useRef(on)
  useEffect(() => {
    if (shown.current === on) return
    shown.current = on
    const element = ref.current
    if (!on || !element) return
    element.focus({ preventScroll: true })
    const { top } = element.getBoundingClientRect()
    if (top < TOP || top > window.innerHeight * .6) {
      element.scrollIntoView({ block: 'start', behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
    }
  }, [on])
  return <Box {...props} ref={ref} tabIndex={-1} hidden={!children} sx={{ scrollMarginTop: TOP, outline: 'none', '&:focus-visible': { outline: '2px solid', outlineColor: 'primary.main', outlineOffset: 4, borderRadius: 1 }, '&[hidden]': { display: 'none' }, ...props.sx }}>{children}</Box>
}
