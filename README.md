# Bastion-Navigator (Module C)

## Overview
**Bastion-Navigator** is the search and ranking layer of the Bastion-RAG Security Governance Framework. It provides high-performance vector search, hybrid retrieval, and re-ranking capabilities while ensuring tenant-level isolation and access-aware filtering.

Navigator integrates with **Qdrant** for vector storage and uses **BGE-M3** embeddings for multilingual support (Korean & English).

## Key Features
- **Vector Search:** High-speed ANN search using HNSW indexing.
- **Hybrid Search:** Combines vector similarity with BM25 lexical search using Reciprocal Rank Fusion (RRF).
- **Reranking:** Refines search results using Cross-encoder models (BGE-reranker).
- **Tenant Partitioning:** Ensures logical isolation of data through metadata filtering.
- **Access-Aware Filtering:** Integrates with **Bastion-Vault** to filter search results based on user permissions and data categories.
- **Multilingual Support:** Optimized for 50/50 Korean and English document sets.

## Architecture
Navigator is composed of several internal components:
- **Orchestrator:** Manages the search pipeline (Embed -> Search -> Rerank -> Filter).
- **Embedder:** Interface for generating vector representations of queries.
- **Searcher:** Integration with Qdrant vector database.
- **Reranker:** Interface for scoring and re-ordering results.
- **Vault Client:** Integration with Module B for access control and anonymization.

## Getting Started

> Navigator ships as a **Python / FastAPI** service — the canonical implementation driven by the `Makefile` and `config/config.yaml`. A secondary Go implementation also lives under `cmd/navigator-cli`.

### Prerequisites
- Python 3.11+
- (Optional) Qdrant 1.10+ for vector storage — without it Navigator falls back to an in-memory mock searcher
- (Optional) Redis for the embedding cache; (Optional) NATS for event streaming
- Embedding/reranker models `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` are downloaded on first run when `embedder.type: local` — set `embedder.type: mock` in the config for a lightweight, dependency-free run

### Install
```bash
make install          # = pip install -e .
# dev extras: make install-dev   (= pip install -e ".[dev]")
```
Using a virtual environment is recommended (`python -m venv .venv && . .venv/bin/activate`).

### Run
```bash
make run              # = python -m navigator.main --config config/config.yaml
# or: make dev
```
Navigator starts the REST API on **:8082** and gRPC on **:9092**.

### Development
- `make test`   — pytest suite
- `make lint`   — ruff check
- `make format` — ruff format
- `make docker-up` / `make docker-down` — run the stack with Docker Compose
- Go Qdrant end-to-end test (REST API → orchestrator → real Qdrant, with the real Vault client): start Qdrant, e.g. `podman run -d --rm -p 16333:6333 docker.io/qdrant/qdrant:v1.12.4`, then `NAVIGATOR_E2E_QDRANT=localhost:16333 go test ./internal/api/rest -run QdrantE2E -v`. Without the variable the test is skipped; CI runs it against a Qdrant service container.

## Vault integration

When `vault.enabled` is true, Navigator asks Vault which data categories a user may read and searches only the matching collections. Vault's REST API requires a Bearer JWT, so Navigator authenticates with a service token:

```yaml
vault:
  enabled: true
  endpoint: http://vault:8081
  auth_token_file: /run/secrets/vault-token   # re-read on every call, so rotation needs no restart
  # auth_token: ""                            # or inline (avoid committing it)
```

The `NAVIGATOR_VAULT_AUTH_TOKEN` environment variable is used when neither is set. The token is an HS256 JWT signed with Vault's `auth.jwt_secret`, with Vault's issuer (default `bastion`) and an `exp` claim; a missing, forged or expired token is rejected with `401`.

- **Fails closed.** If Vault cannot be reached, rejects the token, or returns something unexpected, Navigator searches no collections instead of all of them. An empty permission list from Vault likewise means no access.
- **Per-user decisions.** Navigator sends the request's `department` and `roles` (and `tenant_id`) so Vault decides for the user, not for the service identity. A request with a `user_id` but no department or role is denied, and Vault is not asked. Several roles are unioned.
- **Categories.** Vault's `DC-01`, `DC-02` and `DC-03` map to `customer_data`, `manufacturing_data` and `hr_data`.
- **Caller-supplied categories can only narrow.** A `user.allowed_categories` in the request is intersected with what Vault allows, so it can restrict a user but never grant more. See `server.trust_caller_permissions` below for the opt-in exception.
- **No user means no access.** With Vault enabled, a request without a `user_id` is denied. It is unrestricted only when Vault is disabled (there is then no permission model).

The Go server (`navigator-cli server`) behaves the same way. Its search request carries the user as flat fields: `user_id`, `department`, `roles` and an optional `allowed_categories` that can only narrow Vault's answer. Permissions are cached for `vault.permission_ttl` when `vault.cache_permissions` is true, keyed by tenant, user, department and roles, so a revocation in Vault takes effect once the entry expires. A request Vault denies returns no results with `strategy: "denied"` and never reaches the embedder or vector store. `vault.enabled: true` with an empty `vault.endpoint` is refused at startup instead of silently turning filtering off.

## Events

Navigator publishes its events to NATS at `events.nats_url`, where Tracker reads them. The shipped config points at `nats://nats:4222`, the Docker host name. If NATS is not reachable it keeps retrying, and searches are not affected. Set the URL to `""` to publish nothing.

## Known gaps

- `events.enabled` is accepted in the config but not read: only an empty `events.nats_url` turns events off.
- The token rewriter recognises tokens such as `KR_NAME_4d9e1b`. Vault currently issues `TOK:…` tokens, which it does not match, so they pass through unchanged. `token_rewriter.token_pattern` overrides the pattern, but it needs two groups: a token kind and a six-digit hex suffix.

## Authenticating callers

Navigator acts on the tenant, user, department and roles a caller asserts, so *who may call it* is the control that matters. Set a shared bearer token:

```yaml
server:
  auth_token: ""                  # REQUIRED, or env NAVIGATOR_AUTH_TOKEN; use a long random value
  trust_caller_permissions: false # see below
  allow_unauthenticated: false    # development only: start with no token
```

With a token set, every REST and gRPC call must send `Authorization: Bearer <token>` (gRPC: `authorization` metadata) and otherwise gets `401` / `UNAUTHENTICATED`. This covers search, embed, rerank and the **index** (write) endpoints. The probes (`/v1/health*`, `/v1/metrics`, the gRPC `Health` RPC) stay public. **Navigator refuses to start without a token** (`refusing to start: server.auth_token … is required`). For local development only, `server.allow_unauthenticated: true` starts it with no token and logs warnings that callers are not authenticated. `make start-navigator` generates a random token for each run; give callers the same value, or set `NAVIGATOR_AUTH_TOKEN` yourself.

**`trust_caller_permissions`** (default `false`). When true, a caller's `user.allowed_categories` is authoritative: use it when an authenticated orchestrator has already resolved permissions with Vault and calls `/v1/navigator/search/with-permissions`. Navigator refuses to start with it enabled unless an auth token is set, because trusting the categories only makes sense from a caller you have authenticated. Leave it off to have Navigator re-check every request against Vault.

**Federation.** Peers authenticate to each other the same way. A peer entry may set `auth_token`; otherwise this node's `server.auth_token` is sent. The gRPC server answers under the proto's canonical service name (`bastion.navigator.v1.NavigatorService`, which federation calls) and the legacy `navigator.NavigatorService`.

## gRPC TLS

The gRPC port is plaintext by default. Set a certificate and key (PEM files) under `server:` to serve it over TLS:

```yaml
server:
  grpc_tls_cert: /etc/navigator/tls/server.pem
  grpc_tls_key:  /etc/navigator/tls/server.key
  grpc_tls_client_ca: /etc/navigator/tls/ca.pem   # optional: require client certificates (mutual TLS)
```

- Cert and key must be set together, and `grpc_tls_client_ca` needs both. A missing, unreadable or mismatched file makes Navigator **refuse to start**.
- The files are re-read when they change, so rotation needs no restart; a bad replacement keeps the working certificate.
- The bearer token (see Authenticating callers) still applies inside the TLS connection. With a token configured and no TLS, Navigator logs a warning that the token travels unencrypted.
- These settings cover the gRPC port; terminate TLS in front of the REST port. (The Go `navigator-cli` server reads the same keys.)

**Federation over TLS.** Peers call each other over gRPC, so a peer that serves TLS needs matching client settings on the nodes that call it:

```yaml
federation:
  peers:
    - id: eu-west
      endpoint: navigator-eu.internal:9092
      tls: true
      tls_ca_file: /etc/navigator/tls/ca.pem          # CA that signed the peer's certificate (default: system roots)
      # tls_server_name: navigator-eu.internal        # when the certificate name differs from the endpoint host
      # tls_client_cert: /etc/navigator/tls/client.pem  # only if the peer requires mutual TLS
      # tls_client_key:  /etc/navigator/tls/client.key
```

`scripts/gen-dev-certs.sh` (repository root) creates development certificates for trying this locally.

## API Interfaces
- **REST API:** `:8082` — `/v1/navigator/search`, `/v1/navigator/search/hybrid`, `/v1/navigator/index`, `/v1/navigator/embed`, `/v1/navigator/rerank`, …
- **gRPC:** `:9092`
- **Health:** `GET /v1/health`
- **Metrics:** Prometheus at `GET /v1/metrics`

## Documentation
- [Design Document](DESIGN.md)
- [API Reference](docs/API.md)
- [Configuration Guide](docs/CONFIGURATION.md)
- [Integration & Connection Guide](docs/INTEGRATION.md)
- [SRS Document](docs/bastion_navigator_srs_v1.0_en.md)

**Technical deep-dives (code-based):**
- [Hybrid Search & Reranking](docs/hybrid-reranking.md)
- [Logical Partitioning](docs/logical-partitioning.md)
- [Source Connectors & Delta Indexing](docs/source-connectors.md)
- [Sub-Query Decomposition](docs/sub-query-decomposition.md)

## License
Apache License 2.0

---

References: [Hybrid Reranking](https://codeforlife.dev/bastion-rag-3-navigator-hybrid-reranking/) ([KO](https://codeforlife.dev/bastion-rag-3-navigator-%ed%95%98%ec%9d%b4%eb%b8%8c%eb%a6%ac%eb%93%9c-%eb%a6%ac%eb%9e%ad%ed%82%b9/)) · [Logical Partitioning](https://codeforlife.dev/bastion-rag-3-navigator-logical-partitioning/) ([KO](https://codeforlife.dev/bastion-rag-3-navigator-%eb%85%bc%eb%a6%ac%ec%a0%81-%ed%8c%8c%ed%8b%b0%ec%85%94%eb%8b%9d/)) · [Bastion-RAG](https://codeforlife.dev/bastion-project-security-rag/) · [codeforlife.dev](https://codeforlife.dev/)
