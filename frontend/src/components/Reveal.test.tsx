import { render, screen } from '@testing-library/react'
import { Reveal } from './Reveal'

const at = (top: number) => vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({ top } as DOMRect)
const view = (on: unknown) => <><button>Run</button><Reveal on={on} role="region" aria-label="Outcome">{on ? <p>{String(on)}</p> : null}</Reveal></>

test('an outcome below the fold scrolls into view and takes the focus, once per outcome', () => {
  const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
  at(window.innerHeight + 400)
  const { rerender } = render(view(undefined))
  screen.getByRole('button').focus()
  rerender(view('first'))
  expect(screen.getByRole('region', { name: 'Outcome' })).toHaveFocus()
  expect(scroll).toHaveBeenCalledTimes(1)
  screen.getByRole('button').focus()
  rerender(view('first'))
  expect(screen.getByRole('button')).toHaveFocus()
  rerender(view(undefined))
  expect(screen.getByRole('button')).toHaveFocus()
  rerender(view('second'))
  expect(screen.getByRole('region', { name: 'Outcome' })).toHaveFocus()
  expect(scroll).toHaveBeenCalledTimes(2)
})

test('an outcome that is already on screen takes the focus without moving the page', () => {
  const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
  at(200)
  const { rerender } = render(view(null))
  rerender(view('result'))
  expect(screen.getByRole('region', { name: 'Outcome' })).toHaveFocus()
  expect(scroll).not.toHaveBeenCalled()
})

test('an outcome behind the sticky workflow strip scrolls below it, but not in a dialog, which covers the strip', () => {
  const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) { return this.hasAttribute('data-sticky-header') ? 67 : 0 })
  at(100)
  const page = (on: unknown, role?: string) => <><div data-sticky-header /><div role={role}>{view(on)}</div></>
  const { rerender, unmount } = render(page(null))
  rerender(page('result'))
  expect(scroll).toHaveBeenCalledTimes(1)
  expect(screen.getByRole('region', { name: 'Outcome' })).toHaveStyle({ scrollMarginTop: '139px' })
  unmount()
  const dialog = render(page(null, 'dialog'))
  dialog.rerender(page('result', 'dialog'))
  expect(screen.getByRole('region', { name: 'Outcome' })).toHaveFocus()
  expect(scroll).toHaveBeenCalledTimes(1)
})

test('a restored outcome does not take the focus when the page opens', () => {
  const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
  render(view('restored'))
  expect(document.body).toHaveFocus()
  expect(scroll).not.toHaveBeenCalled()
})
