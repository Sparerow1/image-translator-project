# Test Fixtures

Sample Japanese manga pages for spike tests and golden fixtures.

**These image files are local-only and gitignored — do not commit them to GitHub.**
Full sample pages used by the integration tests live in `samples/ja/` at the
repo root (also gitignored).

## Folder layout

```
fixtures/
└── ja/
    ├── vertical_furigana/   # Vertical JP with furigana (furigana-strip spike)
    ├── vertical_plain/      # Vertical JP, minimal furigana
    ├── horizontal/          # Horizontal JP bubbles
    └── sfx/                 # SFX-heavy JP pages
```

## Naming convention

Use descriptive names so spikes are easy to trace:

```
ja_{orientation}_{feature}_{nn}.png

Examples:
  ja_vertical_furigana_01.png
  ja_horizontal_02.jpg
```

## Intake checklist

Copy **4–10 images** into the matching subfolder on your machine.

Optional: add a **sidecar label file** next to each image (`image.json` for `image.png`):

```json
{
  "regions": [
    {"bbox": [120, 80, 200, 60], "text": "sample dialogue", "is_sfx": false}
  ]
}
```

- `bbox`: `[x, y, width, height]` in pixels

Optional: maintain a local-only `manifest.local.json` per folder (also gitignored) with tags:

| Field | Values |
|-------|--------|
| Orientation | `vertical` / `horizontal` / `mixed` |
| Furigana | `yes` / `no` / `n/a` |
| SFX-heavy | `yes` / `no` |
| Target lang for golden output | `zh` / `en` |

## CI / other developers

Tests that need images skip gracefully when samples are absent (see the
`sample_image_ja` fixture in `tests/conftest.py`). Developers must supply
their own local samples.
