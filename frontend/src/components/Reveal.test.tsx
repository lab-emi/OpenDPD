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

test('a restored outcome does not take the focus when the page opens', () => {
  const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
  render(view('restored'))
  expect(document.body).toHaveFocus()
  expect(scroll).not.toHaveBeenCalled()
})
