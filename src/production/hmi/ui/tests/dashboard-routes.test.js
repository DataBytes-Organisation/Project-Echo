const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { createCheckUserSession } = require("../server/middleware/session");

// Same harness shape as tests/detection-review-routes.test.js: the route module
// is loaded with its dependencies replaced, so the real session middleware runs
// with only Redis and axios stubbed.

const BACKEND = "http://backend.test:9000";
const SUMMARY = "/api/dashboard/summary";
const UPSTREAM = `${BACKEND}/detections/dashboard-summary`;

function load(relative, dependencies) {
  const module = { exports: {} };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, relative), "utf8"), {
    module, exports: module.exports, process: { env: { API_HOST: "backend.test" } }, console,
    require(name) {
      if (!(name in dependencies)) throw new Error(`Unexpected dependency: ${name}`);
      return dependencies[name];
    },
  });
  return module.exports;
}

function harness() {
  const redis = { isOpen: true, on() {}, async get() { return "session-jwt"; } };
  const middleware = load("../server/middleware/index.js", {
    "./verifySignup": {}, redis: { createClient: () => redis },
    "./session": { createCheckUserSession },
  });

  const calls = [];
  const state = { response: { data: { labels: [], series: [] } }, error: null };
  const axios = {
    async get(url, options) {
      calls.push({ url, options });
      if (state.error) throw state.error;
      return state.response;
    },
  };
  const register = load("../server/routes/dashboard.routes.js", {
    axios,
    "../middleware": middleware,
    "../services/apiClient": { API_BASE_URL: BACKEND },
  });

  const routes = new Map();
  register({ get(route, ...handlers) { routes.set(route, handlers); } });

  async function request(route, { token = "session-jwt", query = {} } = {}) {
    const handlers = routes.get(route);
    assert.ok(handlers, `${route} is registered`);
    const req = { path: route, session: token ? { token } : {}, params: {}, query };
    const res = {
      statusCode: 200,
      status(code) { this.statusCode = code; return this; },
      json(body) { this.body = body; return this; },
      send(body) { this.body = body; return this; },
      redirect(url) { this.statusCode = 302; this.location = url; return this; },
    };
    let i = 0;
    const next = async () => { if (handlers[i]) return handlers[i++](req, res, next); };
    await next();
    return res;
  }

  return { request, calls, state, routes };
}

test("registers one read route, behind the session check", () => {
  const h = harness();
  assert.deepEqual([...h.routes.keys()], [SUMMARY]);
  assert.equal(h.routes.get(SUMMARY).length, 2, "session guard plus handler");
});

test("answers a missing or mismatched session with JSON 401, not a redirect", async () => {
  const h = harness();

  const missing = await h.request(SUMMARY, { token: null });
  assert.equal(missing.statusCode, 401);
  assert.equal(missing.location, undefined, "a redirect would break fetch().json()");

  const wrong = await h.request(SUMMARY, { token: "someone-elses-token" });
  assert.equal(wrong.statusCode, 401);

  assert.equal(h.calls.length, 0, "no Backend call before the session is checked");
});

test("forwards the caller's own token to the Backend summary endpoint", async () => {
  const h = harness();
  await h.request(SUMMARY, { query: { days: "8" } });

  assert.equal(h.calls.length, 1);
  assert.equal(h.calls[0].url, UPSTREAM);
  assert.equal(h.calls[0].options.headers.Authorization, "Bearer session-jwt");
  assert.equal(h.calls[0].options.params.days, 8);
});

test("clamps days to the range the Backend accepts, and defaults when absent", async () => {
  // Backend declares Query(8, ge=1, le=30); out of range would be a 422 the
  // chart cannot render, so it is clamped before the call rather than after.
  const cases = [
    [undefined, 8],
    [{ days: "14" }, 14],
    [{ days: "0" }, 1],
    [{ days: "-5" }, 1],
    [{ days: "999" }, 30],
    [{ days: "abc" }, 8],
    [{ days: "" }, 8],
  ];

  for (const [query, expected] of cases) {
    const h = harness();
    await h.request(SUMMARY, query ? { query } : {});
    assert.equal(h.calls[0].options.params.days, expected, `days=${JSON.stringify(query)}`);
  }
});

test("returns the Backend payload unchanged when the call succeeds", async () => {
  const h = harness();
  h.state.response = { data: { labels: ["01/12"], series: [{ name: "s1", data: [3] }] } };

  const res = await h.request(SUMMARY);

  assert.equal(res.statusCode, 200);
  assert.deepEqual(JSON.parse(JSON.stringify(res.body)), {
    labels: ["01/12"], series: [{ name: "s1", data: [3] }],
  });
});

test("maps upstream failures to fixed safe messages and never forwards upstream text", async () => {
  const cases = [
    [401, undefined, 401],
    [403, "Budget exceeded for detections", 403],
    [403, "Not authenticated", 401],
    [429, undefined, 429],
    [503, undefined, 503],
    [500, undefined, 502],
  ];

  for (const [upstream, upstreamMessage, expected] of cases) {
    const h = harness();
    h.state.error = { response: { status: upstream, data: { error: { message: upstreamMessage } } } };

    const res = await h.request(SUMMARY);

    assert.equal(res.statusCode, expected, `upstream ${upstream}`);
    const body = JSON.stringify(res.body);
    if (upstreamMessage) {
      assert.ok(!body.includes(upstreamMessage), "upstream text must not reach the browser");
    }
  }
});

test("a transport failure with no response is a 502, not a crash", async () => {
  const h = harness();
  h.state.error = new Error("connect ECONNREFUSED 10.0.0.5:9000");

  const res = await h.request(SUMMARY);

  assert.equal(res.statusCode, 502);
  assert.ok(!JSON.stringify(res.body).includes("ECONNREFUSED"));
});
