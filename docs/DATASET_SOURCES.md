# ChairVision — Test Dataset Sources & Attribution

All downloaded photographs are excluded from Git via `.gitignore` to respect external redistribution rights. Full machine-readable manifests (URLs, SHA-256 checksums, dimensions, timestamps, and licenses) are stored in:
- [backend/test_images/classrooms/sources.json](file:///Users/subhanfayaz/Development/ChairVision/backend/test_images/classrooms/sources.json)
- [backend/test_images/classrooms/ground_truth.json](file:///Users/subhanfayaz/Development/ChairVision/backend/test_images/classrooms/ground_truth.json)
- [backend/test_images/negative/sources.json](file:///Users/subhanfayaz/Development/ChairVision/backend/test_images/negative/sources.json)
- [backend/test_images/negative/ground_truth.json](file:///Users/subhanfayaz/Development/ChairVision/backend/test_images/negative/ground_truth.json)

---

## 1. Classroom & Chair Photographs (18 Retained)

| Filename | Resolution | Category | Source Website | License Note |
| --- | --- | --- | --- | --- |
| `classroom_01.jpg` | 4032×3024 | `university_classroom_student_view` | George Washington University IT | University website (verify before redistribution) |
| `classroom_02.jpg` | 2074×1234 | `university_classroom_rear_view` | Ohio State University Classroom Directory | University website (verify before redistribution) |
| `classroom_03.jpg` | 800×498 | `university_classroom` | China Medical University Taiwan | University website (verify before redistribution) |
| `classroom_04.webp` | 720×480 | `university_classroom` | Careers360 Gallery | Web gallery (verify before redistribution) |
| `classroom_05.jpg`–`classroom_20.jpg` (excluding removed `09`, `15`) | 682×1023 to 1024×768 | Diverse: office chairs, dark backlit classrooms, auditoriums, plastic/wooden/folding chairs, library interiors | Flickr Public Feed (`www.flickr.com/services/feeds/photos_public.gne`) | Verify individual license on `source_page_url` before redistribution |

---

## 2. Negative Test Photographs (5 Retained — Zero Visible Chairs)

| Filename | Resolution | Category | Source Website |
| --- | --- | --- | --- |
| `negative_01.jpg` | 650×1023 | `empty_corridor` | Flickr Public Feed |
| `negative_02.jpg` | 1024×576 | `empty_corridor` (cart/aisle hard negative) | Flickr Public Feed |
| `negative_03.jpg` | 769×1024 | `empty_gymnasium` (foggy hoop) | Flickr Public Feed |
| `negative_04.jpg` | 683×1024 | `empty_outdoor_wall` (brick archway) | Flickr Public Feed |
| `negative_05.jpg` | 1023×664 | `empty_parking_garage` | Flickr Public Feed |

---

## 3. Rejected, Unavailable & Removed Candidates
1. **`https://classrooms.ucsb.edu/sites/default/files/2023-03/BREN-3526-Slide2.jpg`** — Rejected by validator: `UNSUPPORTED_FORMAT: MPO` (Multi-Picture Object JPEG container, common on iPhones; note for Phase 5 HEIC/MPO normalization).
2. **`commons.wikimedia.org`** — DNS resolution failed from this network (`NameResolutionError`).
3. **`api.openverse.org/v1/images/`** — Returned 2 CC0 photos before throttling with anonymous `HTTP 429`.
4. **`classroom_09.jpg`** — Removed during visual QA (off-topic Flickr tag: portrait of a person).
5. **`classroom_15.jpg`** — Removed during visual QA (off-topic Flickr tag: wall sign/poster).
6. **Near-duplicate skipped** — A duplicate Flickr upload of `classroom_11.jpg` (`Fila de sillas.`) was automatically rejected via 64-bit perceptual aHash check.
