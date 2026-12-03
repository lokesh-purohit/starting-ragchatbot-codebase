# Frontend Changes: Theme Toggle Button

Added a light/dark theme toggle in the top-right corner of the UI.

## `frontend/index.html`
- Added an inline `<script>` in `<head>` that applies the theme (`data-theme` on `<html>`) **before first paint**, so the page never flashes the wrong theme. It uses the saved choice in `localStorage` (`theme`), falling back to the OS `prefers-color-scheme`.
- Added the `#themeToggle` `<button>` (first element in `<body>`, so it's the first Tab stop) containing two inline SVG icons (sun and moon), both `aria-hidden`. The button has an `aria-label`/`title` describing the action ("Switch to light theme" / "Switch to dark theme").
- Cache-busted assets: `style.css?v=12`, `script.js?v=11`.

## `frontend/style.css`
- Added a `:root[data-theme="light"]` palette that overrides the existing CSS variables (same blue accent, light slate surfaces), and set `color-scheme` per theme so native controls/scrollbars match.
- Replaced hard-coded dark-only colors with new variables so they adapt to both themes: `--link-color`, `--link-hover` (source links), `--code-bg` (inline code / `pre`). Also fixed the blockquote border, which referenced an undefined `--primary` variable (now `--primary-color`).
- `.theme-toggle`: fixed 44×44px circular button at top-right, using `--surface`/`--border-color`/`--shadow` to match the existing cards and buttons; hover lift and accent color like the send button; visible `:focus-visible` ring using the existing `--focus-ring`.
- Icon animation: the two icons are stacked; the inactive one rotates 90° and scales/fades out while the active one rotates in (0.4s).
- Smooth theme cross-fade: a `.theme-transition` class (added by JS only during the switch, ~350ms) transitions background/text/border colors across the page without slowing normal hover transitions.
- `prefers-reduced-motion: reduce` disables the icon and cross-fade animations.
- Mobile (≤768px): toggle moves slightly inward and the chat list gets extra top padding so the first message isn't covered.

## `frontend/script.js`
- Added `getCurrentTheme()`, `updateThemeToggleLabel()`, and `toggleTheme()`; the toggle click switches `data-theme`, persists the choice to `localStorage` (wrapped in try/catch), and updates the button's `aria-label`/`title`.
- Wired `themeToggle` into the existing `DOMContentLoaded` setup and `setupEventListeners()`.

## Accessibility
- Native `<button type="button">`: reachable with Tab, activated with Enter/Space.
- Dynamic accessible name announces the action the button will perform.
- Visible focus indicator; decorative SVGs hidden from assistive tech; reduced-motion respected.

---

# Frontend Changes: Light Theme Variant (accessibility pass)

This pass reworks the light theme added with the toggle into a full palette that has been checked for contrast. The dark theme looks the same as before: its new tokens keep the old values.

## Palette (`:root[data-theme="light"]` in `frontend/style.css`)

| Token | Value | Contrast (vs `#f8fafc` / `#fff`) |
|---|---|---|
| `--background` | `#f8fafc` | — |
| `--surface` | `#ffffff` | — |
| `--surface-hover` | `#f1f5f9` | — |
| `--text-primary` | `#0f172a` | 17.1:1 (AAA) |
| `--text-secondary` | `#475569` (was `#64748b`, 4.55:1) | 7.2:1 (AAA) |
| `--primary-color` | `#1d4ed8` (was `#2563eb`) | 6.4:1 as text; white text on it 6.7:1 |
| `--primary-hover` | `#1e40af` | 8.7:1 |
| `--user-message` | `#1d4ed8` | white text 6.7:1 |
| `--border-color` | `#cbd5e1` (was `#e2e8f0`) | decorative dividers |
| `--input-border` (new) | `#8792a2` | 3.2:1 (meets the 3:1 minimum for UI component edges) |
| `--link-color` / `--link-hover` | `#1e40af` / `#1e3a8a` | 8.7:1+ |
| `--error-text` on `--error-bg` | `#b91c1c` on `#fef2f2` | 5.9:1 |
| `--success-text` on `--success-bg` | `#15803d` on `#f0fdf4` | 4.8:1 |
| `--focus-ring` | `rgba(29, 78, 216, 0.35)` | stronger ring on a light background |

Shadows are lighter and tinted with slate (`--shadow`, `--welcome-shadow`, `--button-shadow`) so cards don't look muddy on a light background. `--code-bg` is a solid `#f1f5f9`.

## Removing hard-coded colors
- New tokens are defined in both themes: `--input-border`, `--welcome-shadow`, `--button-shadow`, `--error-bg/-text/-border`, `--success-bg/-text/-border`.
- Hard-coded values now use these tokens: the welcome card shadow, the send-button hover shadow, `.error-message`, and `.success-message`. The old error and success text colors measured only 2.6:1 and 1.7:1 on a light background.
- The chat input and the theme toggle outline now use `--input-border`, so their edges stay visible in light mode.
- In light mode only, assistant message bubbles get a 1px `--border-color` outline, so white bubbles stand out from the near-white page.
- `index.html`: bumped the stylesheet version to `style.css?v=13`.

## Verification
Contrast ratios were calculated with the WCAG 2.1 relative-luminance formula. The page was checked in a browser in light mode with the sidebar panels open and sample user, assistant, source link, code, blockquote, error and success messages.
