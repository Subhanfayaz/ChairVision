# ChairVision — Digital Image Processing (DIP) Algorithms Reference

This document details the modular preprocessing pipeline implemented in **Phase 2** of ChairVision. All thresholds and algorithm parameters are centralized in [config.py](file:///Users/subhanfayaz/Development/ChairVision/backend/app/core/config.py).

> [!IMPORTANT]
> **Better classical image quality metrics do NOT necessarily guarantee better object detection accuracy.**
> Operations such as aggressive CLAHE, heavy denoising, or over-sharpening can raise contrast or Laplacian variance while introducing unnatural textures, halos, or lost high-frequency cues that degrade YOLO11n confidence or recall. Always benchmark **original vs. DIP-enhanced** images empirically against manually annotated real classroom photos (Phase 4).

> [!NOTE]
> **Primary YOLO Input Contract:** Only the normalized/enhanced **3-channel BGR image** (`enhanced_image`) is intended as input for future YOLO11n inference. Grayscale images, Canny edge maps, and morphological edge maps are strictly **analysis and visualization outputs**.

---

## 1. Processing Architecture

```mermaid
flowchart TD
    A["Input Bytes / File<br/>(JPEG, PNG, WEBP)"] --> B["Image Validator<br/>(<=15 MB, <=25 MP pre-decode,<br/>EXIF transpose, BGR uint8)"]
    B --> C["Original Quality Analysis<br/>& Histograms"]
    C --> D{"Mode == ORIGINAL?"}
    D -- Yes --> E["Skip resize & enhancement<br/>(scale = 1.0)"]
    D -- No --> F["Aspect-Ratio Resize<br/>(max_dimension = 1280)"]
    F --> G["Mode Engine<br/>(BALANCED / LOW_LIGHT / ADAPTIVE)"]
    E --> H["Enhanced Quality Analysis<br/>& Histograms"]
    G --> H
    H --> I["Auxiliary Analysis Maps<br/>(Grayscale -> Canny -> Morph Open/Close)"]
    I --> J["PreprocessingResult<br/>(Arrays + JSON Metadata +<br/>Coordinate Transform + Timings)"]
```

### Coordinate Mapping Contract
When aspect-ratio-preserving downscaling changes dimensions from $(W_0, H_0)$ to $(W_p, H_p)$:

$$s_x = \frac{W_p}{W_0}, \quad s_y = \frac{H_p}{H_0}, \quad x_0 = x_p \cdot \frac{W_0}{W_p}, \quad y_0 = y_p \cdot \frac{H_0}{H_p}$$

`CoordinateTransformSchema` stores both forward and inverse scales alongside `exif_orientation`, `exif_transposed`, and helper methods (`map_bbox_to_original`, `map_bbox_to_processed`, `map_point_to_original`) so future YOLO bounding boxes map accurately back to the EXIF-normalized original image.

---

## 2. Image Quality Metrics (`image_quality.py`)

All luminance-based metrics operate on BT.601 grayscale luminance:

$$Y = 0.299 R + 0.587 G + 0.114 B$$

| Metric | Formula / Method | Key Default Thresholds |
| --- | --- | --- |
| Mean Luminance ($\mu$) | $\mu = \frac{1}{HW}\sum_{x,y} Y(x,y)$ | `< 50` very dark, `< 90` dark, `90–175` normal, `175–215` bright, `> 215` very bright |
| Exposure Clipping | $r_{\text{dark}} = \frac{\#(Y \le 10)}{HW},\; r_{\text{bright}} = \frac{\#(Y \ge 245)}{HW}$ | Underexposed if $r_{\text{dark}} \ge 0.25$ or $\mu < 50$; Overexposed if $r_{\text{bright}} \ge 0.20$ or $\mu > 215$ |
| Contrast ($\sigma_c$) | $\sigma_c = \sqrt{\frac{1}{HW}\sum_{x,y}(Y(x,y) - \mu)^2}$ | `< 35` low, `35–75` normal, `> 75` high |
| Sharpness (Laplacian Var.) | $\text{Var}(\nabla^2 Y)$, where $\nabla^2$ is the $3\times 3$ discrete Laplacian | `< 30` very blurry, `< 100` blurry, `< 300` moderate, `>= 300` sharp |
| Noise — Immerkær L1 ($\hat{\sigma}_{L1}$) | $\hat{\sigma}_{L1} = \sqrt{\frac{\pi}{2}} \cdot \frac{1}{6(W-2)(H-2)} \sum |Y * K|$ | Moderate `>= 4.0`, High `>= 10.0` |
| Noise — Robust MAD ($\hat{\sigma}_{\text{MAD}}$) | $\hat{\sigma}_{\text{MAD}} = \frac{\text{median}(|Y * K|)}{0.67449 \times 6}$ | Robust to sparse edges and isolated impulse pixels |
| Impulse Noise Ratio ($r_{\text{imp}}$) | Fraction of pixels in $\{0, 255\}$ with $|Y - \text{median}_{3\times 3}(Y)| \ge 60$ | Moderate `>= 0.005`, High `>= 0.010` |

Where Immerkær's (1996) zero-mean $3\times 3$ kernel is:

$$K = \begin{bmatrix} 1 & -2 & 1 \\ -2 & 4 & -2 \\ 1 & -2 & 1 \end{bmatrix}, \quad \|K\|_2 = \sqrt{36} = 6$$

### Limitations of Heuristic Image Quality Metrics
1. **Scene content ambiguity:** Global mean luminance and clipping ratios cannot distinguish an intentionally dark scene or bright window backlighting from poor camera exposure. Alpha-compositing transparent PNGs onto solid white also inflates `clipped_bright_ratio`.
2. **Texture vs. focus:** High-frequency textures (carpet, ceiling tiles, chair mesh) raise Laplacian variance even when slightly out of focus, whereas a sharp flat wall yields near-zero Laplacian variance.
3. **Texture vs. noise:** Immerkær's estimator assumes additive white Gaussian noise; fine periodic textures and dense sharp edges bias it upward. Pairing L1, MAD, and impulse ratio reduces (but does not eliminate) misclassifications.
4. **Global vs. local contrast:** Standard deviation captures global dispersion only and ignores whether individual dark chairs lack local contrast against dark floors.
5. **No direct accuracy guarantee:** Classical quality scores measure pixel statistics, not semantic object detectability.

---

## 3. Implemented DIP Algorithms

### A. Aspect-Ratio-Preserving Resizing (`image_filters.py`)
- **Purpose:** Bounds compute/memory cost for large photos without distorting object aspect ratios. Never upscales smaller images.
- **Formula:**
  $$s = \min\!\left(1,\; \frac{D_{\max}}{\max(W_0, H_0)}\right), \quad W_p = \text{round}(W_0 s), \quad H_p = \text{round}(H_0 s)$$
- **Interpolation:** `cv2.INTER_AREA` (anti-aliased area averaging for downsampling).
- **Default parameter:** `max_dimension = 1280`.
- **Advantages:** Preserves chair geometry; prevents aliasing; predictable latency.
- **Limitations:** Discards fine detail on very small/distant background chairs if `max_dimension` is too aggressive.

### B. Gaussian Noise Reduction (`image_filters.py`)
- **Purpose:** Suppresses high-frequency noise (used when elevated impulse noise is detected before downstream contrast/edge stages).
- **Formula:**
  $$G_\sigma(x, y) = \frac{1}{2\pi\sigma^2}\exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right), \quad I_{\text{out}} = I * G_\sigma$$
- **Defaults:** `kernel_size = 3`, `sigma = 0.8`.
- **Advantages:** Very fast, separable, smooth attenuation of high-frequency artifacts.
- **Limitations:** Isotropic smoothing blurs edges slightly; for severe salt-and-pepper noise, a nonlinear median filter is theoretically stronger at preserving sharp edges, though Gaussian smoothing measurably reduces impulse spike energy without heavy distortion at `k=3`.

### C. Bilateral Filtering (`image_filters.py`)
- **Purpose:** Edge-preserving denoising that smooths flat regions while keeping chair boundaries sharp.
- **Formula:**
  $$I_{\text{out}}(p) = \frac{1}{W_p}\sum_{q \in \Omega} I(q)\,G_{\sigma_s}(\|p - q\|)\,G_{\sigma_r}(|I(p) - I(q)|)$$
  where $W_p$ normalizes the combined spatial and intensity-range weights.
- **Defaults:** Standard `(d=7, sigma_color=50, sigma_space=50)`; low-light/high-noise `(d=9, sigma_color=65, sigma_space=65)`.
- **Advantages:** Preserves object edges and silhouettes while suppressing sensor noise.
- **Limitations:** Slower than Gaussian blur; excessive `sigma_color` creates a "watercolor" flattening effect that removes subtle textures.

### D. CLAHE on CIELAB Luminance Channel (`image_enhancement.py`)
- **Purpose:** Enhances local contrast in shadow and midtone regions **without distorting color chromaticity** by operating solely on the $L$ channel of CIELAB ($a, b$ remain untouched).
- **Method:** Divides $L$ into an $M \times N$ tile grid, computes each tile's histogram, clips bins above clip limit $C$, redistributes clipped mass uniformly, computes local CDF equalization, and bilinearly interpolates across tile boundaries.
- **Defaults:** `tile_grid_size = (8, 8)`; `clip_limit` = `1.6` (balanced), `2.6` (low-light), `1.5` (adaptive mild), `2.4` (adaptive strong).
- **Advantages:** Brings out dark chairs on dark floors; prevents global over-saturation and hue shifts.
- **Limitations:** High clip limits amplify noise in uniform shadow regions and can introduce tile-boundary contrast halos.

### E. Adaptive Gamma Correction (`image_enhancement.py`)
- **Purpose:** Nonlinear global brightness correction lifting dark shadows or compressing overly bright midtones via a fast 256-entry LUT.
- **Formula:**
  $$\gamma = \text{clip}\!\left(\frac{\ln(\mu_{\text{target}} / 255)}{\ln(\mu / 255)},\; \gamma_{\min},\; \gamma_{\max}\right), \quad s = 255 \cdot \left(\frac{r}{255}\right)^{\gamma}$$
  - $\mu < \mu_{\text{target}} \implies \gamma < 1$ (brightens shadows).
  - $\mu > \mu_{\text{target}} \implies \gamma > 1$ (darkens highlights).
  - Uniform extremes ($\mu \le 1$ or $\mu \ge 254$) skip correction ($\gamma = 1.0$) to avoid `log(0)` / division-by-zero.
- **Defaults:** `target_luminance = 128.0`, `gamma_min = 0.45`, `gamma_max = 2.2`, `gamma_low_light_max = 1.05`, `skip_tolerance = 0.08`.
- **Advantages:** Monotonic, preserves relative ordering, fast $O(HW)$ LUT lookup.
- **Limitations:** Cannot recover genuinely clipped pixels (pure 0 or 255); brightening amplifies dark-region sensor noise.

### F. Thresholded Unsharp Masking (`image_enhancement.py`)
- **Purpose:** Enhances edge crispness on blurry images while avoiding flat-area noise amplification through a coring threshold $\tau$.
- **Formula:**
  $$D = I - (G_\sigma * I), \quad I_{\text{sharp}}(p) = \begin{cases} I(p) + \alpha \cdot D(p) & |D(p)| \ge \tau \\ I(p) & \text{otherwise} \end{cases}$$
- **Defaults:** `kernel_size = 5`, `sigma = 1.2`, `amount` = `0.5` (balanced) / `0.65` (adaptive), `threshold = 3`.
- **Advantages:** Improves edge clarity on moderately soft images; threshold suppresses amplification of tiny flat-region fluctuations.
- **Limitations:** Excessive `amount` creates bright/dark edge halos; skipped automatically when noise is high to prevent amplifying grain.

### G. Canny Edge Detection (`image_edges.py` — Analysis Only)
- **Purpose:** Extracts clean 1-pixel structural contours for visual DIP inspection and edge analysis.
- **Method:** Gaussian pre-smoothing ($5\times 5$), Sobel gradient magnitude/direction, non-maximum suppression, and hysteresis thresholding with median-adaptive thresholds:
  $$t_{\text{low}} = \max\!\left(t_{\min},\; \lfloor (1 - \sigma)\tilde{m} \rfloor\right), \quad t_{\text{high}} = \min\!\left(t_{\max},\; \lfloor (1 + \sigma)\tilde{m} \rfloor\right)$$
  where $\tilde{m} = \text{median}(G_k * Y)$.
- **Defaults:** `sigma = 0.33`, `min_lower = 30`, `max_upper = 200`, `blur_kernel_size = 5`.
- **Advantages:** Automatically adapts hysteresis thresholds to scene brightness; thin well-localized edges.
- **Limitations:** Sensitive to clutter/noise; **must never replace 3-channel color input for YOLO11n**.

### H. Morphological Edge Refinement (`image_edges.py` — Analysis Only)
- **Purpose:** Cleans isolated speckles and bridges minor contour gaps in binary 1-pixel Canny edge maps.
- **Key Engineering Insight:** A standard square $3\times 3$ `MORPH_OPEN` erodes every 1-pixel-wide Canny line to **zero**. Instead, ChairVision applies:
  1. **Directional Opening** (union of horizontal, vertical, main-diagonal, and anti-diagonal length-$k$ line kernels):
     $$E_{\text{open}} = \bigvee_{B_i \in \{B_H, B_V, B_{D1}, B_{D2}\}} (E \circ B_i)$$
     Removes isolated single-pixel speckles while preserving continuous 1-pixel contours.
  2. **Morphological Closing** ($k\times k$ square kernel):
     $$E_{\text{morph}} = E_{\text{open}} \bullet B_{\text{rect}} = (E_{\text{open}} \oplus B_{\text{rect}}) \ominus B_{\text{rect}}$$
     Bridges 1–2 pixel gaps along structural contours.
- **Defaults:** `kernel_size = 3`, `open_iterations = 1`, `close_iterations = 1`.

### I. Grayscale & Luminance Histograms (`image_histogram.py`)
- **Purpose:** Measures exact intensity distributions before and after enhancement, guaranteeing pixel conservation ($\sum_{b=0}^{255} h_b = H \times W$).
- **Outputs:** Both BT.601 grayscale (`grayscale_bt601`) and CIELAB $L$-channel (`lab_luminance`) 256-bin raw counts, normalized probabilities, mean, std, median, `p05`, and `p95`.

---

## 4. Processing Modes

| Mode | Behavior |
| --- | --- |
| `ORIGINAL` | Validation, EXIF orientation, and BGR normalization only. No resizing or enhancement (`scale = 1.0`). |
| `BALANCED` | Optional resize; mild denoising only when noise is elevated; conservative LAB CLAHE (`1.6`); optional unsharp mask (`0.5`) only if blurry and not high-noise. |
| `LOW_LIGHT` | Optional resize; adaptive gamma brightening (`[0.45, 1.05]`); noise-aware bilateral denoising (pre- or post-gamma noise check); LAB CLAHE (`2.6`). |
| `ADAPTIVE` | Optional resize; analyzes quality and selectively runs only needed stages (skips unnecessary enhancements on balanced scenes, avoids sharpening high-noise images). |

---

## 5. Actual Synthetic Test Results

> **Disclaimer:** Results below come from **synthetic geometric scenes** generated by `backend/scripts/generate_test_images.py` for controlled algorithm verification only. They do **not** represent real classroom photographs or chair detection accuracy.

### Batch Run — `ADAPTIVE` Mode (`backend/test_images/`)
| Test Image | Dimensions | Lum (Orig→Enh) | Std (Orig→Enh) | Sharpness Lap Var | Noise $\hat{\sigma}_{L1}$ | Time (ms) | Applied Algorithms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `normal_lighting.jpg` | 640×480 | 127.3 → 127.3 | 51.2 → 51.2 | 555.6 → 555.6 | 0.28 → 0.28 | 13.8 | `none` |
| `low_lighting.jpg` | 640×480 | 41.0 → 116.1 | 14.5 → 21.2 | 44.3 → 396.3 | 0.07 → 0.52 | 16.0 | `adaptive_gamma`, `clahe_lab`, `unsharp_mask` |
| `overexposed.jpg` | 640×480 | 218.1 → 188.4 | 36.3 → 61.7 | 370.0 → 956.1 | 0.31 → 0.55 | 13.8 | `adaptive_gamma` |
| `low_contrast.jpg` | 640×480 | 127.5 → 131.4 | 12.8 → 15.3 | 36.1 → 234.6 | 0.07 → 0.39 | 17.3 | `clahe_lab`, `unsharp_mask` |
| `gaussian_noise.png` | 640×480 | 126.8 → 126.9 | 52.6 → 50.9 | 4081.8 → 695.7 | 13.37 → 3.00 | 26.7 | `bilateral_filter` |
| `salt_and_pepper_noise.png` | 640×480 | 127.3 → 127.3 | 55.0 → 49.7 | 11762.1 → 346.9 | 11.97 → 0.97 | 18.6 | `gaussian_denoise` |
| `blurred.jpg` | 640×480 | 127.3 → 127.4 | 48.5 → 48.6 | 1.9 → 2.9 | 0.04 → 0.05 | 39.0 | `unsharp_mask` |
| `resolution_small_320x240.jpg` | 320×240 | 123.8 → 123.8 | 52.0 → 52.0 | 1272.8 → 1272.8 | 0.93 → 0.93 | 4.7 | `none` |
| `resolution_large_1920x1080.jpg` | 1920×1080 → 1280×720 | 128.9 → 128.9 | 51.5 → 51.2 | 205.5 → 179.6 | 0.08 → 0.07 | 55.7 | `resize_aspect_ratio` |
| `resolution_portrait_900x1600.webp` | 900×1600 → 720×1280 | 129.4 → 129.4 | 50.9 → 50.6 | 221.7 → 148.6 | 0.07 → 0.05 | 62.6 | `resize_aspect_ratio` |
| `grayscale.png` | 640×480 | 127.3 → 127.3 | 51.2 → 51.2 | 550.1 → 550.1 | 0.20 → 0.20 | 13.8 | `none` |
| `transparent_rgba.png` | 640×480 | 156.0 → 136.4 | 73.8 → 85.3 | 675.6 → 824.5 | 0.19 → 0.20 | 18.0 | `adaptive_gamma` |
| `corrupted.jpg` | — | — | — | — | — | — | **Rejected:** `CORRUPTED_IMAGE` |

### Mode Comparison — `low_lighting.jpg`
| Mode | Lum (Orig→Enh) | Std (Orig→Enh) | Lap Var (Orig→Enh) | Time (ms) | Applied Algorithms |
| --- | --- | --- | --- | --- | --- |
| `original` | 41.0 → 41.0 | 14.5 → 14.5 | 44.3 → 44.3 | 34.6 | `none` |
| `balanced` | 41.0 → 47.6 | 14.5 → 16.5 | 44.3 → 168.3 | 18.6 | `clahe_lab`, `unsharp_mask` |
| `low_light` | 41.0 → 116.5 | 14.5 → 20.5 | 44.3 → 163.5 | 17.0 | `adaptive_gamma`, `clahe_lab` |
| `adaptive` | 41.0 → 116.1 | 14.5 → 21.2 | 44.3 → 396.3 | 16.7 | `adaptive_gamma`, `clahe_lab`, `unsharp_mask` |
