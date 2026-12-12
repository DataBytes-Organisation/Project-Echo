import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";

const require = createRequire(import.meta.url);
const { apiFetch, request, errorMessageFrom } = require("./http-client.js");

function jsonResponse(status, data, ok = status >= 200 && status < 300) {
  return {
    ok,
    status,
    headers: { get: () => "application/json" },
    json: async () => data,
    text: async () => JSON.stringify(data),
  };
}

test("request returns status and data without throwing on HTTP errors", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });

  globalThis.fetch = async () => jsonResponse(503, { detail: "unavailable" }, false);
  const result = await request("http://example.test/sensors/alerts", { timeoutMs: 1000 });
  assert.equal(result.status, 503);
  assert.equal(result.ok, false);
  assert.equal(result.data.detail, "unavailable");
});

test("apiFetch returns parsed JSON on success", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });

  globalThis.fetch = async () => jsonResponse(200, { items: [], count: 0 });
  const data = await apiFetch("/sensors/alerts", { timeoutMs: 1000 });
  assert.deepEqual(data, { items: [], count: 0 });
});

test("apiFetch throws a status-bearing error on non-2xx", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });

  globalThis.fetch = async () => jsonResponse(404, { detail: "missing" }, false);
  await assert.rejects(() => apiFetch("/sensors/nope"), (error) => {
    assert.equal(error.status, 404);
    assert.match(String(error.message), /missing/);
    return true;
  });
});

test("request times out through AbortController", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });

  globalThis.fetch = (_url, init) =>
    new Promise((_resolve, reject) => {
      init.signal.addEventListener("abort", () => {
        const error = new Error("aborted");
        error.name = "AbortError";
        reject(error);
      });
    });

  await assert.rejects(() => request("/slow", { timeoutMs: 20 }), (error) => {
    assert.equal(error.status, 408);
    return true;
  });
});

// The HMI's own routes answer with { error: { code, message, details } }, which is
// not the FastAPI { detail } shape the single existing non-2xx test above covers.
// Before errorMessageFrom existed, payload.error was an object where a string was
// expected, so the thrown Error stringified to "[object Object]" and that is what the
// page showed the user. The body below is the exact response captured from a running
// HMI container with the Backend stopped.
test("apiFetch reads the HMI's own nested error envelope, not [object Object]", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });

  globalThis.fetch = async () =>
    jsonResponse(502, {
      error: { code: "UPSTREAM_ERROR", message: "Could not reach the detection service.", details: null },
    }, false);

  await assert.rejects(() => apiFetch("/api/detection-review/detections"), (error) => {
    assert.equal(error.message, "Could not reach the detection service.");
    assert.notEqual(error.message, "[object Object]");
    assert.equal(error.status, 502, "the status must survive for callers that branch on it");
    return true;
  });
});

test("errorMessageFrom handles every error shape the HMI and Backend produce", () => {
  // Backend, FastAPI.
  assert.equal(errorMessageFrom({ detail: "Not authenticated" }), "Not authenticated");

  // FastAPI validation failures put a list of { loc, msg, type } in detail. This is a
  // real one, from POST /hmi/signup with an unlisted gender value.
  assert.equal(
    errorMessageFrom({ detail: [{ loc: ["body", "gender"], msg: "Please select the available gender.", type: "value_error" }] }),
    "Please select the available gender."
  );

  // middleware/session.js answers an unauthenticated /api/ call with a flat string.
  assert.equal(errorMessageFrom({ error: "Authentication required." }), "Authentication required.");

  // The HMI's own route bodies, via errorBody() in the route modules.
  assert.equal(
    errorMessageFrom({ error: { code: "RATE_LIMITED", message: "Too many requests.", details: null } }),
    "Too many requests."
  );

  assert.equal(errorMessageFrom({ message: "Something broke" }), "Something broke");

  // An unknown shape keeps the old behaviour rather than discarding what arrived.
  assert.equal(errorMessageFrom({ weird: true }), '{"weird":true}');

  // Nothing usable: apiFetch falls back to its own "Request failed: <status>".
  assert.equal(errorMessageFrom(null), "");
  assert.equal(errorMessageFrom(undefined), "");
  assert.equal(errorMessageFrom({ error: {} }), '{"error":{}}');
});

test("apiFetch falls back to the status when the body carries no message", async (t) => {
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });

  globalThis.fetch = async () => ({
    ok: false,
    status: 500,
    headers: { get: () => "text/plain" },
    json: async () => null,
    text: async () => "",
  });

  await assert.rejects(() => apiFetch("/api/whatever"), (error) => {
    assert.equal(error.message, "Request failed: 500");
    return true;
  });
});
