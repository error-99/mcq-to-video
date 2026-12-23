# Bundled Bengali fonts

Downloaded 2026-12-23 for MCQ Reel Studio. The selected font file is copied
into every render ZIP as `fonts/<file>` and used for the preview/render frames.

| File | Source | Licence |
|---|---|---|
| HindSiliguri-Regular.ttf, HindSiliguri-Bold.ttf | https://github.com/google/fonts/tree/main/ofl/hindsiliguri | SIL OFL 1.1 (`HindSiliguri-OFL.txt`) |
| NotoSansBengali-Regular.ttf, NotoSansBengali-Bold.ttf | Google Noto Fonts (system `fonts-noto` package; upstream: https://github.com/google/fonts/tree/main/ofl/notosansbengali) | SIL OFL 1.1 (`NotoSansBengali-OFL.txt`) |
| Kalpurush.ttf | https://github.com/hmoazzem/bangla-fonts (Kalpurush by OmicronLab / Tanbin Islam Siyam) | Free Bengali font, as distributed upstream |
| SolaimanLipi.ttf | https://github.com/shiftenterdev/bangla-font (SolaimanLipi, Ekushey) | SIL OFL 1.0, per the font's embedded licence notice |

The same `.ttf` files are mirrored in `backend/fonts/` for the local Python
pipeline (`backend/main.py`).
