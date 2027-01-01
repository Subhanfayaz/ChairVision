# ChairVision — iOS Setup & Signing Notes (Phase 6)

## 1. Verified Host Toolchain

- **OS:** macOS 27.3 (`arm64`, Apple Silicon M5)
- **Flutter:** 3.50.2 (stable)
- **Dart:** 3.14.2
- **Xcode:** 27.2 (`27B52`)
- **CocoaPods:** 1.17.0
- **Connected Physical Device:** `Rexx` (`00008110-001640EA34EA801E`, iOS 27.2.1 `24B156`)
- **Existing Signing Team (preserved):** `DEVELOPMENT_TEAM = 74D5J6YRAT`
- **Bundle Identifier:** `com.chairvision.chairvision`
- **Deployment Target:** iOS `15.0`

---

## 2. Permissions & Info.plist Configuration

Configured in [`mobile/ios/Runner/Info.plist`](../mobile/ios/Runner/Info.plist):

| Key | Purpose |
| --- | --- |
| `CFBundleDisplayName` | `ChairVision` |
| `NSCameraUsageDescription` | Capture classroom photographs for chair detection and counting |
| `NSPhotoLibraryUsageDescription` | Select classroom photographs from Photos (native limited-picker friendly) |
| `NSPhotoLibraryAddUsageDescription` | Save annotated detection result images to Photos |
| `NSLocalNetworkUsageDescription` | Reach the local development FastAPI backend over Wi-Fi during Phase 6/7 testing |
| `NSAppTransportSecurity` → `NSAllowsLocalNetworking: true` | Narrowly allows HTTP to local RFC1918 LAN backends without enabling unrestricted insecure HTTP (`NSAllowsArbitraryLoads` is **not** enabled) |

When the backend is deployed over **HTTPS** on Railway (Phase 8), ATS requires no special exceptions for production traffic.

---

## 3. Running on a Physical iPhone (Local Wi-Fi Testing)

1. Connect the iPhone and MacBook to the **same Wi-Fi network**.
2. Determine the MacBook's current LAN IP (it can change after reconnecting):
   ```bash
   ipconfig getifaddr en0
   ```
   *(Current verified IP during Phase 6: `192.168.100.224`.)*
3. Start the FastAPI backend bound to all interfaces (`0.0.0.0`) with your LAN IP included in `TRUSTED_HOSTS` (required because `backend/app/core/settings.py` defaults to `localhost,127.0.0.1,testserver`):
   ```bash
   cd backend
   TRUSTED_HOSTS=localhost,127.0.0.1,192.168.100.224 .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
4. Launch the Flutter app pointing at that LAN IP:
   ```bash
   cd mobile
   flutter run --dart-define=API_BASE_URL=http://192.168.100.224:8000
   ```
5. On the first launch, iOS may prompt for:
   - **Local Network** permission → tap *Allow* so the app can reach the MacBook backend.
   - **Camera** permission → tap *Allow* when opening the camera.
   - **Photos** permission → limited selection or full access works for picking images; add-only permission is requested when saving annotated results.

---

## 4. App Icons & Bundle Hygiene

- All iOS app icon sizes in `mobile/ios/Runner/Assets.xcassets/AppIcon.appiconset/` have been replaced with original programmatically generated emerald-green ChairVision icons (chair silhouette inside scanning brackets).
- Existing Xcode `DEVELOPMENT_TEAM` and signing configuration were preserved untouched.
- Never commit provisioning profiles, `.p12` certificates, or signing secrets.
