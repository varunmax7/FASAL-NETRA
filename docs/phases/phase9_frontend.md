# Phase 9 — React Dashboard
**Owner**: A6 (Frontend) · **Blocked by**: Phase 8 DoD (openapi.json) · **Blocks**: Phase 10

## Goal
Build an interactive dashboard that visualises FASAL-NETRA's four intelligence layers — crop type, phenology stage, moisture stress, and irrigation advisory — on a MapLibre map with a time slider and field detail sidebar.

## DoD artifact
```
frontend/
├── src/
│   ├── components/
│   │   ├── Map.tsx
│   │   ├── LayerPanel.tsx
│   │   ├── FieldSidebar.tsx
│   │   ├── TimeSlider.tsx
│   │   ├── StressChart.tsx
│   │   └── ProvenancePanel.tsx
│   ├── hooks/
│   │   ├── useFields.ts
│   │   ├── useAdvisory.ts
│   │   └── useStressHistory.ts
│   └── App.tsx
├── package.json
└── vite.config.ts
```

Validation checklist:
- [ ] `npm run dev` starts without error
- [ ] Map loads centred on Nizamabad mandal (18.67°N, 78.09°E, zoom=11)
- [ ] Layer switcher shows all 4 layers; toggling changes tile overlay
- [ ] Clicking a field polygon opens the sidebar with advisory card
- [ ] Time slider scrubs through composites; map tiles update
- [ ] Stress chart shows LSWI z-score time series with stage bands
- [ ] Provenance panel shows data sources + model versions
- [ ] `npm run build` succeeds (no TS errors)

## Stack
```json
{
  "dependencies": {
    "react": "^18",
    "maplibre-gl": "^4",
    "deck.gl": "^9",
    "@deck.gl/react": "^9",
    "recharts": "^2",
    "@tanstack/react-query": "^5"
  },
  "devDependencies": {
    "typescript": "^5",
    "vite": "^5",
    "@types/react": "^18"
  }
}
```
Use `shadcn/ui` for UI components (Button, Card, Slider, Badge, Tabs).

## Component specs

### `Map.tsx`
```tsx
// MapLibre GL JS base map
// Center: [78.09, 18.67], zoom: 11
// Base style: Stamen Toner Lite or OSM (self-hosted tiles)
// Overlay: deck.gl GeoJsonLayer for field polygons (colour by crop_class)
// Overlay: tile layers for each analysis layer (MapLibre raster source → TiTiler)
// onClick on field polygon → setSelectedFieldId → open sidebar
```

**Crop class colours** (must match these exactly for judge demo):
```ts
const CROP_COLORS: Record<string, string> = {
  paddy_rice:       "#4CAF50",   // green
  cotton:           "#FFFFFF",   // white
  maize:            "#FFC107",   // amber
  soybean:          "#8BC34A",   // light green
  fallow:           "#FF9800",   // orange
  non_agricultural: "#9E9E9E",   // grey
};
```

**Phenology stage colours**:
```ts
const STAGE_COLORS: Record<string, string> = {
  germination:   "#E3F2FD",
  vegetative:    "#66BB6A",
  reproductive:  "#FFA726",
  maturation:    "#FFD54F",
  harvest:       "#8D6E63",
};
```

**Stress severity colour scale**: white → yellow → orange → red (0→1→2→3)

### `LayerPanel.tsx`
```tsx
// Left panel with layer toggle buttons
// Layers: "Crop Type" | "Phenology Stage" | "Stress Severity" | "Irrigation Advisory"
// Active layer shown as highlighted button
// Each layer has a colour legend (horizontal gradient + labels)
```

### `FieldSidebar.tsx`
```tsx
// Right sidebar, appears on field click
// Shows:
//   - Field ID + crop class badge
//   - Current phenology stage (with stage progress bar: germination→harvest)
//   - Stress severity gauge (0–3 colour-coded)
//   - Advisory card:
//       Irrigate: YES/NO (large, colour-coded)
//       Depth: Xmm | Volume: X L/ha
//       Days until critical: X
//       Confidence: X% (with confidence bar)
//       Reasoning: <text from IrrigationPrescription.reasoning>
//   - Ks water stress coefficient display
```

### `TimeSlider.tsx`
```tsx
// Bottom bar with a slider over 10-day composites
// Dates: Jun 1, Jun 11, Jun 21, Jul 1, ... Oct 21, Oct 31 (2024)
// On slide: update active date → refetch tiles + advisory
// Show current date label above slider thumb
```

### `StressChart.tsx`
```tsx
// Recharts LineChart showing LSWI z-score over the season
// X-axis: dates
// Y-axis: z-score (±3 range)
// Background colour bands per phenology stage (from stage sequence)
// Horizontal threshold lines (per-stage stress threshold from config)
// Red circles at stress alert time steps
// Tooltip: date, LSWI value, stage name, threshold
```

### `ProvenancePanel.tsx`
```tsx
// Collapsible footer
// Shows: Data Sources | Date Range | Model Versions | Generated At
// Populated from provenance block of last API response
```

## API hooks (`src/hooks/`)
```ts
// useAdvisory.ts
export function useAdvisory(fieldId: number, date: string) {
  return useQuery({
    queryKey: ["advisory", fieldId, date],
    queryFn: () => fetch(`/api/advisory/${fieldId}?date=${date}`).then(r => r.json()),
  });
}

// useFields.ts
export function useFields(bbox: string) {
  return useQuery({
    queryKey: ["fields", bbox],
    queryFn: () => fetch(`/api/fields?bbox=${bbox}`).then(r => r.json()),
  });
}
```

## Vite proxy config (`vite.config.ts`)
```ts
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": { target: "http://localhost:8000", rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
});
```

## Paste-ready agent prompt

> You are A6, the Frontend agent for FASAL-NETRA. Phase 9 — React Dashboard.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase9_frontend.md` before writing code.
> Gate-in: `api/openapi.json` must exist (Phase 8 DoD). Read it to understand the exact response shapes.
>
> Tasks:
> 1. Scaffold the Vite + React + TypeScript project in `frontend/`
> 2. Install: maplibre-gl, deck.gl, recharts, @tanstack/react-query, shadcn/ui
> 3. Implement all 6 components and 3 API hooks (exact specs in phase doc)
> 4. Use the exact crop class + stage colour codes from the spec
> 5. Every component must read provenance from API response and populate ProvenancePanel
> 6. `npm run build` must succeed with zero TypeScript errors
>
> Do NOT invent API endpoints — consume only what is in `api/openapi.json`.
> Write `echo "Phase 9 DoD met: $(date -u)" >> docs/status.md` when complete.
