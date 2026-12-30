# Security Policy

## Supported Versions

Only the latest minor release line of each xGPU repository receives security fixes.

| Version | Supported |
| --- | --- |
| Latest release (`v*` on `master`/`main`) | Yes |
| Older releases | No (upgrade to latest) |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via GitHub Security Advisories:
- Go to the repository's **Security -> Advisories -> New draft security advisory** (Private Vulnerability Reporting).

Please include:
1. Affected repository, version/commit SHA, and deployment mode (Compose, Helm, Desktop, or native agent).
2. Clear reproduction steps or proof-of-concept payload.
3. Expected security invariant and observed impact.

We acknowledge valid reports within **72 hours** and target coordinated remediation and advisory publication within **14 days** for critical/high findings.

## Verifying Release Artifacts & Supply Chain

All official xGPU releases publish verifiable cryptographic artifacts:

- **Container images (`ghcr.io/tbs093a/xgpu-*`)**: signed keyless via Sigstore Cosign OIDC and accompanied by GitHub SLSA Build Provenance attestations (`gh attestation verify oci://ghcr.io/tbs093a/<image>:<tag> --owner TBS093A`).
- **Native binaries & installers (`xgpu-agent`, `xgpu-desktop`)**: published with mandatory `.sha256` checksums verified automatically by both `xgpu-agent` self-update and `XGPU Desktop`, plus GitHub SLSA Build Provenance attestations (`gh attestation verify <artifact> --owner TBS093A`).
