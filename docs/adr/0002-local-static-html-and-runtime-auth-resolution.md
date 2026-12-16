---
status: superseded by ADR-0003
---

# Static HTML Digest generation on a persistent host with runtime auth resolution

Daily Digests are generated on a persistent host—either locally via macOS `launchd` for direct `file://` browsing or on a persistent Linux VM via a `systemd` timer and static file server such as Caddy—while `models.json` declares runtime authentication strategies (`alcf_globus` or `env`) rather than storing static credentials or running in stateless cloud CI. ALCF Inference Service relies on 48-hour Globus bearer tokens refreshed from a host-local cache that requires interactive High-Assurance re-authentication approximately every 30 days (surfaced via HTML diagnostic banners, desktop notifications, and optional headless webhook alerts), making stateless runners like GitHub Actions impractical. Rendering self-contained static HTML avoids custom application backend maintenance and `file://` CORS restrictions while supporting optional zero-backend HTTPS static hosting, at the deliberate cost of forgoing browser-side state mutations such as ratings or bookmarks.
