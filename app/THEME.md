# THEME.md — BSF Optimizer V2 Visual Style Contract

> Extracted verbatim from the V1 frontend (`frontend/`). This is the binding style
> contract for V2. Match these tokens exactly; do not invent new values.
> Layout and component arrangement may differ in V2, but every color, font, spacing
> unit, and interactive style must trace back to this file.

---

## 1. Color Palette

Extracted from `frontend/src/index.css` (CSS custom properties) and
`frontend/tailwind.config.js`.

| Token | Hex / RGBA | Usage |
|-------|-----------|-------|
| `--color-primary` | `#84cc16` (lime-500) | CTA buttons, active states, primary accent |
| `--color-primary-bright` | `#a3e635` (lime-400) | Hover state for primary elements |
| `--color-bg` | `#050a05` | Page background |
| `--color-surface` / `surface-1` | `#0d1a0d` | Card backgrounds, modals |
| `--color-surface-2` | `#132013` | Inner card sections, inputs, secondary surfaces |
| `--color-border` | `rgba(132, 204, 22, 0.15)` | All borders (glass effect) |
| `--color-text` | `#f0fdf0` | Primary body text |
| `--color-text-muted` | `#6b7280` | Secondary / helper text |
| `--color-accent` | `#ffffff` | Headings (h1–h6) |
| `--color-cyan` | `#22d3ee` (cyan-400) | Secondary data callouts (moisture, aeration) |
| `--color-yellow` | `#facc15` (yellow-400) | Warning states |
| `--color-red` | `#ef4444` (red-500) | Danger / error states |

### Glow Effects (box-shadow)
| Situation | Shadow |
|-----------|--------|
| Primary button default | `0 0 15px rgba(132, 204, 22, 0.2)` |
| Primary button hover | `0 0 25px rgba(132, 204, 22, 0.4)` |
| Glass card hover | `0 0 20px rgba(132, 204, 22, 0.15)` |
| Glass card hover (strong) | `0 0 20px rgba(132, 204, 22, 0.3)` |
| Navbar (scrolled) | `border-b: rgba(132, 204, 22, 0.15)` |

---

## 2. Typography

Extracted from `frontend/tailwind.config.js` and `frontend/src/index.css`.

| Role | Font | Weight | Notes |
|------|------|--------|-------|
| Body / UI | **Inter** | 400–600 | `font-sans`; Google Fonts |
| Headings / Display | **Space Grotesk** | 600–700 | `font-display`; `tracking-tight` |

- Headings (`h1`–`h6`): `font-display`, `tracking-tight`, color `#ffffff` (accent)
- Body: `font-sans`, antialiased, color `#f0fdf0`
- Muted labels: `#6b7280`, often `text-xs` + `uppercase` + `tracking-widest`
- Monospace data (e.g. C:N values): `font-mono`, reduced opacity

---

## 3. Spacing Scale

Standard Tailwind scale (rem-based). Key values used:

| Class | Pixels |
|-------|--------|
| `p-3` | 12px |
| `p-4` | 16px |
| `p-5` | 20px |
| `p-6` | 24px |
| `p-8` | 32px |
| `p-10` | 40px |
| `gap-3` | 12px |
| `gap-4` | 16px |
| `gap-8` | 32px |

---

## 4. Border Radius

| Class | Value | Context |
|-------|-------|---------|
| `rounded-lg` | 8px | Buttons, inputs, small chips |
| `rounded-xl` | 12px | Inner sections, AI message boxes |
| `rounded-2xl` | 16px | Cards (`GlassCard`), major panels |
| `rounded-full` | 9999px | Pills/badges, progress bars, scrollbar thumb |

---

## 5. Component Styles

### GlassCard
```
background: #0d1a0d at 60% opacity  (surface-1/60)
backdrop-filter: blur(12px)         (backdrop-blur-md)
border: 1px solid rgba(132, 204, 22, 0.15)
border-radius: 16px                 (rounded-2xl)
transition: all 300ms
hover box-shadow: 0 0 20px rgba(132, 204, 22, 0.15)
```

### Button — Primary
```
background: #84cc16
color: #050a05  (dark background, not white)
border-radius: 8px                  (rounded-lg)
height: 40px (default), 48px (lg), 32px (sm)
padding: 0 16px (default), 0 32px (lg)
font-weight: 500 (medium)
box-shadow: 0 0 15px rgba(132, 204, 22, 0.2)
hover background: #a3e635
hover box-shadow: 0 0 25px rgba(132, 204, 22, 0.4)
hover scale: 1.05 (nav CTA) / no scale for body buttons
active scale: 0.95
transition: all
```

### Button — Ghost
```
background: transparent
color: #f0fdf0
border: 1px solid rgba(132, 204, 22, 0.15)
border-radius: 8px
hover background: #132013  (surface-2)
```

### Button — Danger
```
background: rgba(239, 68, 68, 0.1)
color: #ef4444
border: 1px solid rgba(239, 68, 68, 0.2)
hover background: rgba(239, 68, 68, 0.2)
```

### Badge / Pill
```
background: rgba(132, 204, 22, 0.1)
color: #84cc16
border: 1px solid rgba(132, 204, 22, 0.3)
border-radius: 9999px               (rounded-full)
padding: 4px 12px
font-size: 10–12px
font-weight: 600 (semibold)
text-transform: uppercase
letter-spacing: widest (0.1em)
```

### Input
```
background: #050a05                 (bg)
border: 1px solid rgba(132, 204, 22, 0.15)
border-radius: 8px                  (rounded)
focus border: #84cc16              (border-primary)
focus outline: none
color: #f0fdf0
```

### Progress Bar
```
track: #132013                      (surface-2), rounded-full, h-2 or h-3
fill: #84cc16                       (primary), rounded-full
transition: width 500ms
```

### Navbar
```
height: 64px
position: fixed, top-0, full-width, z-50
default: transparent, no border
scrolled (>50px): background #050a05 at 80% opacity + backdrop-blur-md
                  border-bottom: rgba(132, 204, 22, 0.15)
transition: all 300ms
Logo text: font-display bold text-xl, hover color: #84cc16
Nav links: text-sm medium, active: #84cc16, inactive: #6b7280, hover: #a3e635
```

### Scrollbar (WebKit)
```
width/height: 8px
track: #050a05
thumb: #132013, rounded-full
thumb hover: rgba(132, 204, 22, 0.5)
```

---

## 6. Animation Conventions

Extracted from `framer-motion` usage across pages.

| Pattern | Config |
|---------|--------|
| Page/section enter | `initial: {opacity:0, y:20}` → `animate: {opacity:1, y:0}` |
| Modal/card appear | `initial: {opacity:0, scale:0.95}` → `animate: {opacity:1, scale:1}` |
| Loading spinner | `border-2 border-t-primary rounded-full animate-spin` (CSS) |
| Stat counter | Framer Motion spring, duration 2s, no bounce |
| Button press | `active:scale-95` (CSS) |
| Nav hover scale | `hover:scale-105` (CSS, nav CTA only) |
| Custom cursor | Separate `CustomCursor` component with spring-lag effect |

---

## 7. Chart Colors (Recharts, from package.json)

No chart implementations found in V1 (Recharts is a dependency but not used in
the salvageable pages). For V2, use these palette-consistent data colors:

| Series | Color | Notes |
|--------|-------|-------|
| Primary metric | `#84cc16` | Biomass, PPO |
| Secondary metric | `#22d3ee` | Moisture, baseline |
| Warning / out-of-band | `#facc15` | C:N warning |
| Error / mortality | `#ef4444` | Mortality, RL failure |
| Grid / axis | `rgba(132, 204, 22, 0.1)` | Subtle grid lines |
| Tooltip background | `#0d1a0d` | surface-1 |
| Tooltip border | `rgba(132, 204, 22, 0.3)` | |

---

## 8. Custom Cursor

V1 has a `CustomCursor` React component that replaces the OS cursor with a
spring-animated dot + ring effect. The body sets `cursor: none`.
V2 may preserve or drop this at the implementer's discretion, but the `cursor: none`
rule must be matched if the cursor component is included.

---

## 9. Key Libraries (from `frontend/package.json`)

| Library | Version | Role |
|---------|---------|------|
| React | ^18.2.0 | Framework |
| React Router DOM | ^6.22.0 | Routing |
| Framer Motion | ^11.0.0 | Animations |
| GSAP + @gsap/react | ^3.12.0 | Advanced animations |
| Three.js + R3F/Drei | ^0.161.0 / ^8.15 | 3D backgrounds |
| Recharts | ^2.12.0 | Charts |
| Zustand | ^4.5.0 | State management |
| Axios | ^1.6.0 | API client |
| Lucide React | ^0.344.0 | Icons |
| TailwindCSS | ^3.4.0 | Styling |
| Vite | ^5.1.0 | Build tool |
