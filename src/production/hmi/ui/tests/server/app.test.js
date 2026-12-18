const assert = require("node:assert/strict");
const test = require("node:test");

async function withServer(app, fn) {
  const server = await new Promise((resolveServer) => {
    const listener = app.listen(0, "127.0.0.1", () => resolveServer(listener));
  });
  try {
    const { port } = server.address();
    await fn(`http://127.0.0.1:${port}`);
  } finally {
    await new Promise((resolveClose, rejectClose) => {
      server.close((error) => error ? rejectClose(error) : resolveClose());
    });
  }
}

test("createApp returns an Express app without listening or connecting", () => {
  const { createApp } = require("../../server/app");
  let connected = false;
  const app = createApp({
    redisClient: { connect: async () => { connected = true; } },
    databases: { connect: async () => { connected = true; } },
  });

  assert.equal(typeof app, "function");
  assert.equal(typeof app.listen, "function");
  assert.equal(connected, false);
});

test("notification read-all route is registered before notification id routes", async () => {
  const { createApp } = require("../../server/app");
  const calls = [];
  const notificationStore = {
    async listNotifications() {
      return { notifications: [{ id: "n1", read: false }], unreadCount: 1 };
    },
    async setNotificationFlags(ids, patch) {
      calls.push({ ids, patch });
    },
  };

  const app = createApp({
    requireApiSession: (req, res, next) => next(),
    notificationStore,
    redisClient: { isOpen: true, async connect() {}, async get() { return null; } },
  });

  await withServer(app, async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/notifications/read-all`, { method: "PATCH" });
    assert.equal(response.status, 200);
    assert.deepEqual(calls, [{ ids: ["n1"], patch: { read: true } }]);
  });
});

test("sensor-specific routes run before the wildcard API proxy", async (t) => {
  const { createApp } = require("../../server/app");
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });

  const app = createApp({
    redisClient: { isOpen: true, async connect() {}, async get() { return null; } },
  });

  await withServer(app, async (baseUrl) => {
    globalThis.fetch = async (url, options) => {
      if (String(url).startsWith(baseUrl)) return previousFetch(url, options);
      return {
        status: 200,
        headers: { get: () => "application/json" },
        json: async () => ({ items: [{ sensorId: "node_1", status: "Online" }], count: 1 }),
        text: async () => "{}",
      };
    };

    const response = await fetch(`${baseUrl}/sensors/updates`);
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.source, "backend");
    assert.equal(body.items[0].sensorId, "node_1");
  });
});

test("/iot/nodes keeps the session guard before /iot/nodes/:nodeId", async () => {
  const { createApp } = require("../../server/app");
  const app = createApp({
    checkUserSession: (req, res) => res.status(401).json({ error: "Authentication required." }),
    redisClient: { isOpen: true, async connect() {}, async get() { return null; } },
  });

  await withServer(app, async (baseUrl) => {
    const response = await fetch(`${baseUrl}/iot/nodes`);
    assert.equal(response.status, 401);
    assert.deepEqual(await response.json(), { error: "Authentication required." });
  });
});

// tests/detection-review-routes.test.js loads that route module directly and
// hands it a fake app. It covers the behaviour well, including the JSON 401
// for a caller with no session, but it passes whether or not server/app.js
// ever calls the module. That is how the registration went missing without
// turning the suite red: the module was correct, nothing wired it up, and the
// Detection Review page got "Cannot GET" instead of its data.
//
// This asks the assembled app what it actually registered, so deleting the
// require in createApp fails here. It reads the router rather than issuing a
// request because the route's guard closes over the shared Redis client, and
// with no Redis running a request sits in connection retries.
test("detection-review routes are registered on the app, not merely defined", () => {
  const { createApp } = require("../../server/app");
  const app = createApp({
    redisClient: { isOpen: true, async connect() {}, async get() { return null; } },
    databases: { connect: async () => {} },
  });

  const router = app._router || app.router;
  const registered = new Map(
    router.stack
      .filter((layer) => layer.route)
      .map((layer) => [layer.route.path, layer.route.stack.length])
  );

  for (const path of [
    "/api/detection-review/detections",
    "/api/detection-review/detections/:id",
    "/api/detection-review/detections/:id/similar",
  ]) {
    assert.ok(
      registered.has(path),
      `${path} is not registered, so a caller gets 404 instead of the page data`
    );
    // guard plus handler. One handler would mean the route answers without
    // checking the session.
    assert.equal(registered.get(path), 2, `${path} is not behind the session check`);
  }
});

// Same reasoning as the detection-review check above. tests/dashboard-routes.test.js
// exercises the module with a fake app, which passes whether or not createApp
// calls it, and an unregistered route is exactly how issue #1094 happened.
test("dashboard summary route is registered on the app, and the page asks for that path", () => {
  const { createApp } = require("../../server/app");
  const app = createApp({
    redisClient: { isOpen: true, async connect() {}, async get() { return null; } },
    databases: { connect: async () => {} },
  });

  const router = app._router || app.router;
  const layer = router.stack.find((l) => l.route && l.route.path === "/api/dashboard/summary");

  assert.ok(layer, "/api/dashboard/summary is not registered, so the dashboard gets 404");
  assert.equal(layer.route.stack.length, 2, "route is not behind the session check");

  // The 404 in #1094 was a mismatch between caller and server, so pin both ends.
  const fs = require("node:fs");
  const path = require("node:path");
  const dashboardJs = fs.readFileSync(
    path.join(__dirname, "..", "..", "public", "features", "admin-dashboard", "dashboard.js"),
    "utf8"
  );
  assert.match(dashboardJs, /\/api\/dashboard\/summary/, "the page must call the route that exists");
  assert.doesNotMatch(
    dashboardJs,
    /"\/detections\/dashboard-summary/,
    "the page must not call the HMI path that has no route"
  );
});
