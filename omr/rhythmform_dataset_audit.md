# RhythmForm 150k dataset audit

Measured from the public EIDF S3 bucket `eidf262-rhythmform-synthetic-data-v100`
(CC BY 4.0; 2026-12 audit via S3 ListObjectsV2):

| Scope | Objects | Bytes | Decimal GB | GiB |
|---|---:|---:|---:|---:|
| Entire bucket | 700,303 | 35,841,942,195 | 35.842 | 33.38 |
| `images/` | 177,183 | 15,770,970,208 | 15.771 | 14.69 |

- The catalogue describes ~150k synthetic drum scores (150,001 apparent score
  IDs appear across images, SMT, PDF and base MusicXML; extra XML files include
  repeat-modified variants and logs). The buckets' object/file count is larger
  than the catalogue's 700,859-file metadata estimate or changes over time;
  treat these as measured bucket totals at audit time.
- Per-score pair includes PNG + SMT + MusicXML (+ PDF). RhythmForm labels are
  **SMT token sequences**, not YOLO bounding boxes. The current detector
  notebook uses a 2,000-image subset as teacher-pseudo-labelled train data;
  full 150k would mainly benefit an end-to-end RhythmForm/SMT transformer or a
  much larger pseudo-labelled detector run.
- Full bucket storage (35.84 GB) exceeds typical free Google Drive quotas and
  is not needed for the current ~10.5k-image 21-class YOLO plan.
- Hardware verdict: **T4 16 GB is enough** for `yolo11s.pt`, `imgsz=1024`,
  `batch=8`, `workers=2`, 80 epochs (~2-4 h train, 30-90 min prep, early
  stopping may shorten). **L4 24 GB is optional**, useful for YOLO11m at
  `batch=16`/1024, faster iteration, or if expanding to tens/hundreds of
  thousands of RhythmForm pages. The full 150k dataset is not required now;
  continue with the T4 notebook and 2k RhythmForm subset.

Licence: RhythmForm synthetic data v1.0.0, CC BY 4.0 —
<https://catalogue.eidf.ac.uk/dataset/eidf262-rhythmform_synthetic_data_v100>.
