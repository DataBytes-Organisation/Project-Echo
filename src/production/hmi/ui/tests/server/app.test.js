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

test("session cookie survives app recreation with a stable COOKIE_SECRET", async () => {
  const { createApp } = require("../../server/app");
  const { loadEnvironment } = require("../../server/config/environment");

  const env = {
    NODE_ENV: "production",
    COOKIE_SECRET: "stable-integration-test-secret",
  };

  function createTestApp() {
    const app = createApp({
      config: loadEnvironment(env),
      redisClient: {
        isOpen: true,
        async connect() {},
        async get() { return null; },
      },
    });

    app.get("/__test/session/create", (req, res) => {
      req.session.user = "test-user";
      res.json({ created: true });
    });

    app.get("/__test/session/check", (req, res) => {
      res.json({
        user: req.session.user || null,
      });
    });

    return app;
  }

  let cookieHeader;

  await withServer(createTestApp(), async (baseUrl) => {
    const response = await fetch(
      `${baseUrl}/__test/session/create`
    );

    assert.equal(response.status, 200);

    const cookies = response.headers.getSetCookie();

    assert.ok(cookies.length >= 2);

    cookieHeader = cookies
      .map((cookie) => cookie.split(";")[0])
      .join("; ");
  });

  await withServer(createTestApp(), async (baseUrl) => {
    const response = await fetch(
      `${baseUrl}/__test/session/check`,
      {
        headers: {
          Cookie: cookieHeader,
        },
      }
    );

    assert.equal(response.status, 200);

    const body = await response.json();

    assert.equal(body.user, "test-user");
  });
});
