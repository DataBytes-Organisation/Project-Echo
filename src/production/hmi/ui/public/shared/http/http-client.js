/**
 * Shared HTTP helper for HMI browser pages and Node route proxies.
 * FR-D1: one common client instead of per-file AbortController/fetch copies.
 *
 * Browser: load via <script src="/shared/http/http-client.js"> -> window.EchoHttp
 * Node:    const { apiFetch, request } = require("../public/shared/http/http-client.js");
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.EchoHttp = api;
    // Convenience for classic admin scripts that already call apiFetch(...).
    if (typeof root.apiFetch !== "function") {
      root.apiFetch = api.apiFetch;
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const DEFAULT_TIMEOUT_MS = 8000;

  /**
   * Low-level request. Does not throw on HTTP error status codes.
   * Throws on timeout / network failure.
   *
   * @returns {Promise<{ status: number, ok: boolean, data: any }>}
   */
  async function request(url, options = {}) {
    const { timeoutMs = DEFAULT_TIMEOUT_MS, headers, signal, ...rest } = options;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    if (signal) {
      if (signal.aborted) controller.abort();
      else signal.addEventListener("abort", () => controller.abort(), { once: true });
    }

    try {
      const response = await fetch(url, {
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
          ...(headers || {}),
        },
        signal: controller.signal,
        ...rest,
      });

      const contentType = response.headers.get("content-type") || "";
      const data = contentType.includes("application/json")
        ? await response.json().catch(() => null)
        : await response.text().catch(() => "");

      return {
        status: response.status,
        ok: response.ok,
        data,
      };
    } catch (error) {
      if (error && error.name === "AbortError") {
        const timeoutError = new Error("Request timed out");
        timeoutError.status = 408;
        timeoutError.name = "AbortError";
        throw timeoutError;
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Pull a human-readable message out of an error payload.
   *
   * Three shapes reach this client, and the previous single expression read only
   * two of them:
   *   { detail: "..." }                   FastAPI, what the Backend returns
   *   { error: "..." }                    middleware/session.js, the 401
   *   { error: { code, message, ... } }   the HMI's own route bodies
   *
   * The third put an object where a string was expected, so the thrown Error
   * stringified to "[object Object]" and the page showed that to the user
   * instead of the message the route had written. The HMI's own error bodies are
   * the shape its pages meet most, so reading it is what lets a page use this
   * client at all.
   */
  function errorMessageFrom(payload) {
    if (payload === null || payload === undefined) return "";
    if (typeof payload === "string") return payload;
    if (typeof payload !== "object") return String(payload);

    const detail = payload.detail;
    if (typeof detail === "string" && detail) return detail;
    // FastAPI validation errors put a list of {loc, msg, type} here.
    if (Array.isArray(detail)) {
      const first = detail.find((entry) => entry && typeof entry.msg === "string" && entry.msg);
      if (first) return first.msg;
    }

    const err = payload.error;
    if (err && typeof err === "object" && typeof err.message === "string" && err.message) {
      return err.message;
    }
    if (typeof err === "string" && err) return err;

    if (typeof payload.message === "string" && payload.message) return payload.message;

    // Unknown shape: keep the old behaviour rather than discard what arrived.
    return JSON.stringify(payload);
  }

  /**
   * Browser-facing helper: returns parsed payload, throws on non-2xx / timeout.
   */
  async function apiFetch(path, options = {}) {
    try {
      const result = await request(path, options);
      if (!result.ok) {
        const message = errorMessageFrom(result.data);
        const error = new Error(message || `Request failed: ${result.status}`);
        error.status = result.status;
        throw error;
      }
      return result.data;
    } catch (error) {
      if (error && error.name === "AbortError" && error.status === 408) {
        const timeoutError = new Error("Request timed out while loading sensor data");
        timeoutError.status = 408;
        throw timeoutError;
      }
      throw error;
    }
  }

  return {
    DEFAULT_TIMEOUT_MS,
    request,
    apiFetch,
    errorMessageFrom,
  };
});
