"use strict";

// Authenticated read-only proxy for the admin dashboard summary chart.
//
// public/features/admin-dashboard/dashboard.js asked the HMI for
// /detections/dashboard-summary, which the HMI has never served, so the page
// showed "Dashboard data could not be loaded" (issue #1094). The endpoint lives
// on the Backend at /detections/dashboard-summary.
//
// Issue #1094 suggested a wildcard /detections/* proxy alongside the existing
// /sensors/* one. That is deliberately not what this does. proxyToApi in
// routes/proxy.routes.js carries no session guard and forwards req.method
// unchanged, so a wildcard would expose every Backend detections verb to an
// unauthenticated caller. This forwards one GET, behind the session check, with
// the caller's own token, as routes/detection-review.routes.js does.
//
// Mounted under /api/ so an unauthenticated call gets a JSON 401 from
// checkUserSession instead of a redirect to the login page, which fetch() would
// follow and then fail trying to parse as JSON.

const axios = require("axios");
const { checkUserSession } = require("../middleware");
const apiClient = require("../services/apiClient");

const API_BASE_URL = apiClient.API_BASE_URL;
const REQUEST_TIMEOUT_MS = 10000;

// Mirrors Query(8, ge=1, le=30) on dashboard_summary_endpoint in
// backend/app/routers/detections.py, so a silly value is clamped here rather
// than coming back from the Backend as a 422 the chart cannot render.
const DAYS_DEFAULT = 8;
const DAYS_MIN = 1;
const DAYS_MAX = 30;

function boundedInt(value, fallback, min, max) {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function errorBody(code, message) {
  return { error: { code, message, details: null } };
}

// Upstream text is never forwarded to the browser; the status picks a fixed,
// safe message. Backend auth and budget failures share HTTP 403, so the
// upstream message is read only to tell those two apart, as in
// routes/map.routes.js and routes/detection-review.routes.js.
function sendUpstreamError(res, error) {
  const status = error.response?.status;
  const upstreamMessage = error.response?.data?.error?.message;
  const isBudget = typeof upstreamMessage === "string" && /budget/i.test(upstreamMessage);

  if (status === 401 || (status === 403 && !isBudget)) {
    return res.status(401).json(errorBody("UNAUTHENTICATED", "Your session has expired. Please log in again."));
  }
  if (status === 403) {
    return res.status(403).json(errorBody("FORBIDDEN", "Dashboard data is temporarily unavailable. Please contact an administrator."));
  }
  if (status === 429) {
    return res.status(429).json(errorBody("RATE_LIMITED", "Too many requests. Please wait a moment and try again."));
  }
  if (status === 503) {
    return res.status(503).json(errorBody("SERVICE_UNAVAILABLE", "Dashboard data is temporarily unavailable. Please try again later."));
  }
  return res.status(502).json(errorBody("UPSTREAM_ERROR", "Could not reach the dashboard data service."));
}

module.exports = function registerDashboardRoutes(app) {
  app.get("/api/dashboard/summary", checkUserSession, async (req, res) => {
    const params = { days: boundedInt(req.query?.days, DAYS_DEFAULT, DAYS_MIN, DAYS_MAX) };

    try {
      const response = await axios.get(`${API_BASE_URL}/detections/dashboard-summary`, {
        params,
        headers: { Authorization: `Bearer ${req.session.token}` },
        timeout: REQUEST_TIMEOUT_MS,
      });
      return res.json(response.data);
    } catch (error) {
      return sendUpstreamError(res, error);
    }
  });
};
