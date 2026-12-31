# Security & Privacy Policy (Ghost Detection Pro)

## Supported Versions

| Version | Supported | Security Updates |
| --- | :---: | --- |
| `2.7.x` | :white_check_mark: | Active (Ed25519 OTA + CodeQL + Gitleaks) |
| `2.5.x – 2.6.x` | :warning: | Upgrade recommended to `2.7.0` |
| `< 2.5.0` | :x: | Unsupported |

## Cryptographic & KVKK (6698) Architecture

Ghost Detection Pro is designed as an **Edge-First, Zero-Plaintext-At-Rest** security platform:

| Layer | Protection Mechanism |
| --- | --- |
| **Store ↔ Central Hub Transport** | Mandatory **TLS 1.2+** with Ed25519-signed certificate pinning (`hub_link.py` ↔ `hub_tls.py`) or CA-verified domain HTTPS (`enable_domain_tls.sh`). Plain HTTP requests for private data, commands, logs, evidence, or OTA are refused. |
| **Central Hub Database (`hub.db`)** | Column-level **AES-256-GCM** encryption (`hub_vault.py`, bound with column-name AAD) for license keys, store names, emails, IP addresses, Telegram Chat IDs, admin notes, pilot reports, and diagnostic logs. |
| **Evidence Clips & Thumbnails** | Mandatory **head/face anonymization** (`kvkk_blur_faces`) before any clip is saved or transmitted. Cloud evidence backups are stored per-file encrypted with **AES-256-GCM** and auto-deleted within `<= 30 days`. |
| **Store Secrets on Windows** | Protected with **Windows DPAPI** (`app_storage.py`), never stored in plaintext config files or exported into diagnostic logs (`redact_secrets` + regex token scrubbing). |
| **Licenses & OTA Updates** | Signed with **Ed25519** (`vendor_signing.py`, `license_crypto.py`). Only public keys ship in the client; OTA ZIP bundles enforce strict path whitelists, SHA-256 checksums, `py_compile` syntax gates, and automatic rollback on failure. |
| **Automated Hub Backups** | Daily hot `sqlite3 .backup()` compressed, **AES-256-GCM** encrypted, and verified via immediate round-trip decrypt + `PRAGMA integrity_check` (`backup_hub.py`). |
| **Public Repository Policy** | All `.env`, `.cred`, `hub_data.key`, `vendor_signing.key`, `.dpapi`, `.pfx`, `.pem`, `.enc`, and database files are strictly gitignored and verified on every commit via **Gitleaks**, **Bandit**, and **GitHub CodeQL**. |

## Reporting a Vulnerability

Please **do not** open public GitHub Issues for sensitive security vulnerabilities.

1. Submit a private advisory directly at: https://github.com/cfrmstf3-ctrl/GHOST-DETECTION/security/advisories/new
2. Or contact the maintainer via email: `security@ghostdetection.local` (or GitHub profile `@cfrmstf3-ctrl`).
3. Include steps to reproduce, affected version/file, and potential impact.
4. **Disclosure SLA:** We acknowledge reports within **48 hours**, triage severity within **72 hours**, and release verified Ed25519-signed patches promptly.
