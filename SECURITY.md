# Security Policy

## Reporting a Vulnerability
If you discover a security issue in this repository, please **do not** open a public issue containing exploit details or credentials. Report it privately via GitHub Security Advisories for this repository.

## Secret & Environment Handling
- Never commit `.env` files, API keys, private keys (`*.pem`, `*.key`, `*.p12`, `*.pfx`), or user databases (`*.db`, `*.sqlite*`).
- Copy the provided `.env.example` templates to local `.env` files and generate a unique cryptographically secure `WEBHOOK_SECRET` (minimum 64 random bytes) shared between `backend-node/.env` and `backend-python/.env`.
- Never expose private credentials in frontend `VITE_*` variables.

## Deployment Note
This application is configured primarily for **local single-user workstation execution** (`127.0.0.1`). Before exposing it to the public internet:
1. Enable multi-user authentication (JWT/sessions) and RBAC.
2. Put `/uploads` and `/outputs` behind authenticated download endpoints.
3. Place the services behind HTTPS (TLS 1.3) and configure strict `CORS_ORIGINS`.
