# Public drum-notation pages

A small, legally reusable evaluation corpus of historical drum/percussion
manuals plus modern openly licensed samples. The committed files are:

- `manifest.json` — metadata for every included page/image: `id`,
  `source_group`, `title`, `author`, `year`, `source_url`, `license`,
  `license_evidence_url`, `kind`, `page`, `local_filename`, `width`, `height`,
  `sha256`, plus `download_url` and (for historical books)
  `source_pdf_filename` used by the downloader.
- `contact_sheets/sheet-01.jpg` … `sheet-09.jpg` — labeled 4×4 thumbnail grids
  covering all 141 included pages (JPEG quality 76, ~3.1 MB total).
- `download_public_pages.py` — reproducible downloader/renderer and contact-sheet
  builder driven by `manifest.json`.
- `.gitignore` excludes `raw/`, so downloaded PDFs and full-resolution page images
  are never committed.

## Summary

**Total included pages/images: 141**

| Source group | Count | License | Source / license evidence |
|---|---:|---|---|
| `military_drummer` | 12 | Public domain | [IA: TheMilitaryDrummerAManual](https://archive.org/details/TheMilitaryDrummerAManual) (Carl E. Gardner, 1918) |
| `army_regulations` | 9 | Public domain | [IA: armyregulationsf00nevi](https://archive.org/details/armyregulationsf00nevi) (Nevins/Vaas, 1864) |
| `bruce_fifer_guide` | 12 | Public domain | [IMSLP image index 631455](https://imslp.org/wiki/Special:ImagefromIndex/631455) (George B. Bruce, 1865) |
| `hart_instructor` | 10 | Public domain | [IA: colhchartsnewimp00hart](https://archive.org/details/colhchartsnewimp00hart) (Col. H. C. Hart, c. 1860s) |
| `ez_method_drums` | 8 | Public domain | [Commons: E Z Method How To Play The Drums](https://commons.wikimedia.org/wiki/File:E_Z_Method_How_To_Play_The_Drums_(IA_ezmethodhowtopla00unse).pdf) (1923) |
| `instructions_trumpet_drum` | 9 | Public domain | [Commons: Instructions for the Trumpet and Drum (1915)](https://commons.wikimedia.org/wiki/File:Instructions_for_the_Trumpet_and_Drum_(1915).pdf) (USMC) |
| `manual_field_musics` | 9 | Public domain | [Commons: Manual for field musics, 1935](https://commons.wikimedia.org/wiki/File:Manual_for_field_musics,_1935_(IA_manualforfieldmu00unit).pdf) (USMC) |
| `drummers_instructor` | 9 | Public domain | [IA: drummersinstruct0000rumr](https://archive.org/details/drummersinstruct0000rumr) (Rumrille/Holton, 1817) |
| `fife_instructer` | 8 | Public domain | [IA: fifeinstructerco00unse](https://archive.org/details/fifeinstructerco00unse) (c. 1830s) |
| `modern_school_drum` | 8 | Public domain | [IA: modernschoolford00keac_0](https://archive.org/details/modernschoolford00keac_0) (Keach/Burditt, 1859) |
| `strube_instructor` | 8 | Public domain | [IA: strubesdrumfifei00stru](https://archive.org/details/strubesdrumfifei00stru) (Gardiner A. Strube, 1870) |
| `yankee_doodle_method` | 11 | Public domain | [IA: yankeedoodlemeth00mcge](https://archive.org/details/yankeedoodlemeth00mcge) (Robert E. McGeary, 1920) |
| `rhythmform_synthetic` | 24 | CC BY 4.0 | [RhythmForm Synthetic Dataset v1.0.0 (EIDF)](https://catalogue.eidf.ac.uk/dataset/eidf262-rhythmform_synthetic_data_v100) |
| `commons_notation` | 4 | Public domain | Wikimedia Commons files (see per-entry `source_url`/`license_evidence_url`) |

### Counts by license

| License | Count |
|---|---:|
| Public domain | 117 |
| CC BY 4.0 | 24 |

All historical items are pre-1929 US publications (or US Government works)
hosted on Internet Archive, Wikimedia Commons, or IMSLP with public-domain
status recorded on their file/detail pages. RhythmForm synthetic samples are
published under CC BY 4.0 per its EIDF catalogue and repository `LICENSE`.

## Contact sheets

Each sheet is a 4×4 grid (16 entries) with `id`, title, license, kind and PDF
page label. Sheets are built in manifest order.

- `contact_sheets/sheet-01.jpg` — entries 1–16 (Military Drummer / Army Regulations / Bruce)
- `contact_sheets/sheet-02.jpg` — entries 17–32
- `contact_sheets/sheet-03.jpg` — entries 33–48
- `contact_sheets/sheet-04.jpg` — entries 49–64
- `contact_sheets/sheet-05.jpg` — entries 65–80
- `contact_sheets/sheet-06.jpg` — entries 81–96
- `contact_sheets/sheet-07.jpg` — entries 97–112
- `contact_sheets/sheet-08.jpg` — entries 113–128 (includes RhythmForm samples)
- `contact_sheets/sheet-09.jpg` — entries 129–141 (RhythmForm + Commons notation)

## Reproducing

From this directory:

```bash
# Download source PDFs/images/render PDF pages into ignored raw/, then rebuild sheets
python3 download_public_pages.py

# Or only one stage
python3 download_public_pages.py --download
python3 download_public_pages.py --sheets --per-sheet 16 --cols 4 --quality 76
```

Requirements: Python 3 with Pillow, and either `requests` (or stdlib fallback);
for PDF rendering either PyMuPDF (`pymupdf`/`fitz`) or poppler `pdftoppm`.
PDF pages are rendered at up to 1600 px on the long side. The IMSLP file-index
page can present an interactive bot check, so in a scripted environment the
IMSLP PDF may need to be supplied manually in `raw/history/` before re-running
the renderer.

## Selection and skipped sources

- Historical pages were selected from already-rendered page images for
  notation-dense content and spread across each manual; one corrupt rendered
  page (`manual_field_musics` p. 84) was skipped.
- Commons Drum-notation candidates were filtered to Public domain / CC0 only.
  16 small images were selected, but `upload.wikimedia.org` returned HTTP 429
  rate-limit errors for 12 of them; the 4 successfully fetched Public-domain
  images are included. The remaining 12 were skipped due to the timeout/rate
  limit. Commons CC BY-SA files were not included to avoid introducing additional
  share-alike obligations without review.
- No source with unclear or non-free licensing was included.
