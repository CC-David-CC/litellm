# WebOS Responses bridge

QCodex can attach its native thread, turn and goal IDs to a Responses request. The bridge forwards valid UUIDs to the gateway under the caller's WebOS identity. A goal requires both thread and turn identifiers. The gateway owns the account-scoped usage receipt and ledger charge.

When QCodex forks a named saved chat, it sends the parent thread ID along with the child thread and turn. This branch forwards the parent ID when the child identifiers match the current request. The gateway can then recognize the first question in the fork and ask the selected worker for the caller's saved prefix. The client still sends the conversation history, so the worker can answer when its checkpoint is unavailable.

The service accepts stateless `POST /v1/responses` through Caddy and uses the LiteLLM 1.109.1 SDK to translate JSON and streaming events. WebOS owns authentication, request admission, tier selection and CC settlement. The service opens only its systemd-managed Unix socket and uses a fixed loopback WebOS upstream.

For each request, the bridge uses the caller’s bearer for free model discovery, then for a single translated Chat Completions call. The gateway derives the owner and key ID from the credential. Caddy overwrites the forwarded IP with the address from its trusted ingress. The bridge forwards that address and the idempotency key on the model call, and returns the gateway request ID. When QCodex supplies thread and turn UUIDs, the bridge forwards them to the gateway for account-scoped worker placement. Successful responses include the verified worker group when the gateway identified the deployment. The raw bearer lives in request memory. The service has no access log, transcript database, shared customer credential or request retries. Tool definitions describe functions executed by the client.

Send conversation history inline with `store: false`. This route supports text, embedded images on vision tiers, client-side tools, mapped reasoning levels and SSE. Stateful response lookup, hosted tools and WebSockets are outside this route. The normal WebOS account transcript policy applies to model requests. The request header `X-Qcodex-Output-Limits` optionally supplies per-model upper limits selected in Qcodex. An explicit `max_output_tokens` takes precedence.

## Install

The bridge connects to the local WebOS API on port 38141 by default. For
an independent gateway, set `WEBOS_INFERENCE_HTTP_PORT` in a service
override to match its listener. Only a loopback port is configurable.
For example, a gateway listening on port 38555 uses the following override.

```ini
[Service]
Environment=WEBOS_INFERENCE_HTTP_PORT=38555
```

On the gateway host, install from this branch with administrator privileges.

```sh
install -d -m 0755 /opt/webos-responses
python3 -m venv /opt/webos-responses/venv-1.109.1
/opt/webos-responses/venv-1.109.1/bin/pip install 'litellm==1.109.1'
install -m 0644 webos/bridge.py /opt/webos-responses/bridge.py
install -m 0644 webos/webos-responses.{service,socket} /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now webos-responses.socket
```

Use the Responses route from the [WebOS public inference Caddy configuration](https://github.com/CC-David-CC/WebOS/blob/webos/public-inference-api/deploy/public-inference/site.caddy). WebOS Chat Completions must be available on the local gateway address in the service. Run the tests against a local fixture with the same virtual environment.

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True /opt/webos-responses/venv-1.109.1/bin/python -m unittest discover -s webos
```
