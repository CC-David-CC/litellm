# WebOS Responses bridge

QCodex can attach its native thread, turn and goal IDs to a Responses request. The bridge forwards valid UUIDs to the gateway under the caller's WebOS identity. A goal requires both thread and turn identifiers. The gateway owns the account-scoped usage receipt and ledger charge.

When QCodex forks a named saved chat, it sends the parent thread ID along with the child thread and turn. This branch forwards the parent ID when the child identifiers match the current request. The gateway can then recognize the first question in the fork and ask the selected worker for the caller's saved prefix. The client still sends the conversation history, so the worker can answer when its checkpoint is unavailable.

The service accepts stateless `POST /v1/responses` through Caddy and uses the LiteLLM 1.109.1 SDK to translate JSON and streaming events. WebOS owns authentication, request admission, tier selection and CC settlement. The service opens only its systemd-managed Unix socket and uses a fixed loopback WebOS upstream.

For each request, the bridge uses the caller’s bearer for free model discovery, then for a single translated Chat Completions call. The gateway derives the owner and key ID from the credential. Caddy overwrites the forwarded IP with the address from its trusted ingress. The bridge forwards that address and the idempotency key on the model call, and returns the gateway request ID. When QCodex supplies thread and turn UUIDs, the bridge forwards them to the gateway for account-scoped worker placement. Successful responses include the verified worker group when the gateway identified the deployment. The raw bearer lives in request memory. The service has no access log, transcript database, shared customer credential or request retries. Tool definitions describe functions executed by the client.

Send conversation history inline with `store: false`. This route supports text, embedded images on vision tiers, client-side tools, mapped reasoning levels and SSE. Stateful response lookup, hosted tools and WebSockets are outside this route. The normal WebOS account transcript policy applies to model requests. The request header `X-Qcodex-Output-Limits` optionally supplies per-model upper limits selected in Qcodex. An explicit `max_output_tokens` takes precedence. A per-model upper limit can be 1 through 400,000 tokens. The input and generated output share the model’s context window. The worker and billing gateway determine how much of the requested output can fit.

## Continuing a conversation

Keep the Responses items in the client’s saved thread. A reasoning item, assistant message, function call and matching result each have their own meaning. The gateway derives Chat Completions messages for a single request. To reopen a chat, send its saved items again. Switching workers uses the same history.

Chat Completions can send null text alongside reasoning or tool calls. Those become distinct Responses items. Empty text beside a tool does not create a blank assistant message. A reply with no text, reasoning or tool calls fails at the provider boundary. A Responses message with empty assistant content fails before admission. When a reasoning item contains both a summary and plain text, the bridge passes both to the provider and leaves the saved item intact.

If a shell command returns a zero byte, the gateway shows the model the four printable characters `\x00` in the tool result. This works even for a result saved by an older client. It leaves the file, saved transcript, images, user text and function arguments unchanged. To reproduce this, return a string such as `"left\u0000right"` in a `function_call_output` with a matching call ID, then ask another question.

Streaming text appears as it arrives. The bridge waits for a valid completion and the end of the provider stream before marking individual items done. A cutoff cannot turn a partial argument into an executable command. When a turn fails, correct the indicated problem or send a new message from the last completed step. Responses input errors include the item position and field and return HTTP 400 before a model call. Retrying identical invalid input will fail again.

WebOS uses HTTP 429 with `account_busy` for occupied account slots and `tier_busy` for a busy worker. Follow the server’s `Retry-After` guidance and reuse the original idempotency key. Once a provider has started generating, an interrupted reply may have a charge. Check the receipt before resending.

## Starting a goal

Use `/goal` followed by the work you want done. A saved goal can be reopened with `qcodex resume`. Check its status with `/goal` and use `/goal resume` if it is paused or stalled. If an earlier attempt reported that a call ID was required, keep the existing conversation.

The native goal extension sends `agent.goal_objective` as named, untrusted context. This is a Responses `function_call_output` with an agent namespace, a name and no `call_id`. The bridge uses the native user-message fallback, with the text delimited by `<external_goal_objective>` and `</external_goal_objective>`. It does not add a tool invocation. Actual tool outputs such as the result of `update_goal` still require the ID of a matching call. The saved native items remain intact.

## Waiting for a model

Ordinary API calls keep immediate admission or a busy response. A qcodex client can opt into a short wait on `POST /v1/responses` with `X-Qcodex-Wait-Seconds` from 1 to 60 and a stable `Idempotency-Key`. Reuse that key and reduce the remaining wait after an explicit pre-stream capacity refusal.

The bridge counts requests it is forwarding for each model up to the slot count in the authenticated catalog. An opted-in client can wait its turn before the billing gateway receives the request. Waiters for the same model proceed in order. Disconnecting a waiting client removes it. The gateway authenticates again before admission. Only an admitted generation can incur a model charge.

The wait list belongs to one running bridge process. It stores no transcript on disk. It has room for 16 waiting requests and up to 128 MiB of combined incoming and translated JSON for those requests. A timeout or full wait list returns HTTP 429 with `capacity_wait_ended`. The existing request size limit still applies. Direct Chat Completions traffic, another bridge process or an unavailable worker can still cause a capacity refusal. No request is replayed by the bridge.

## Structured answers and qcodex chat names

The WebOS Responses endpoint accepts `text.format.type` set to `json_schema`. For example, qcodex can ask the model for a short name for a conversation. The name is a separate model request and uses the same API key and account credits as a reply. A client can see the gateway request ID and worker group in the headers.

```json
{
  "model": "qwen4-llm-49-gpu",
  "input": "Give a short title for a chat about planning a picnic.",
  "store": false,
  "stream": true,
  "text": {
    "format": {
      "type": "json_schema",
      "name": "codex_output_schema",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 35}},
        "required": ["title"],
        "additionalProperties": false
      }
    }
  }
}
```

Send a closed object schema and require each field. Fields can be strings, numbers, integers, booleans, arrays or closed objects. The bridge accepts up to 64 fields per object, five levels below the root and a serialized schema of at most 16 KiB. Use letters, digits, hyphens and underscores in field names. A required text field can use `["string", "null"]` with length limits. This lets a qcodex recap set `next_action` to a short suggestion or to JSON null when nothing remains. Other unions, references, patterns and remote schemas are unsupported.

### How the bridge selects a format

The authenticated model catalog lists direct formats in `webos.structured_output`. For an answer without tools, use `text.format` with a supported JSON schema or `{"type":"json_object"}`. A route that lists `gbnf` can also take a single inline `grammar` string, for example `root ::= "yes"`. Leave out tools and `text.format` when sending a grammar. The gateway checks the full answer before returning constrained text, including when streaming.

An interactive GPU request can still offer functions alongside a schema. On that path, and on routes that lack direct schema support, the bridge requests one metered function call. A response can contain a client function or the validated final answer. That transport reserves `structured_response`. On CPU routes advertising direct output, a structured answer omits optional tools. A required tool choice is rejected before generation. Use a separate tool turn when the operation must run. A JSON object without a schema requires a direct route.

QCodex 0.179 asks for one title of 1 to 35 characters, without tools. The bridge recognizes the strict `codex_output_schema` above on direct JSON routes and caps the call at 512 output tokens. A smaller requested budget still applies. Qwen uses Off for naming. When a provider offers Low and lacks Off, the bridge uses Low for that metadata request.

Ordinary replies keep their own settings. Omitting the output limit lets the worker use the space remaining after the prompt, subject to the account's available credits. An explicit limit from 1 to 400000 is a ceiling within that shared context. A smaller balance or a larger prompt can reduce the actual grant.

### Similar commands in different apps

The client can offer two `execute` functions in separate namespaces. LiteLLM qualifies the names when preparing Chat Completions messages and restores the original names and namespaces in Responses results. Keep the namespace with the call in saved history. The signed WebOS broker controls which apps can offer a tool, and the chosen editor controls each operation.

A model can send a tool name or call ID in several pieces. The bridge joins the pieces for each call before it announces the tool. Text and reasoning still stream as they arrive. A client can show progress from the argument events. Wait for `response.completed` and check the selected window and permissions before running a command. Match each result by `call_id` and keep its namespace with the original call when resuming a conversation

An unsupported schema returns HTTP 400 before generation. Incomplete or invalid structured results return HTTP 502 with the gateway request ID when available. Completed work can still cost credits. The bridge never retries generation on its own.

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
/opt/webos-responses/venv-1.109.1/bin/pip install 'litellm==1.109.1' 'jsonschema==4.26.0'
install -m 0644 webos/bridge.py webos/capacity.py webos/conversation.py webos/structured_output.py /opt/webos-responses/
install -m 0644 webos/webos-responses.{service,socket} /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now webos-responses.socket
```

Use the Responses route from the [WebOS public inference Caddy configuration](https://github.com/CC-David-CC/WebOS/blob/webos/public-inference-api/deploy/public-inference/site.caddy). WebOS Chat Completions must be available on the local gateway address in the service. Run the tests against a local fixture with the same virtual environment.

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True /opt/webos-responses/venv-1.109.1/bin/python -m unittest discover -s webos
```
