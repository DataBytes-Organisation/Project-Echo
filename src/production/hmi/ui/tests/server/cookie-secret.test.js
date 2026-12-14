
const test = require("node:test");
const assert = require("node:assert/strict");

const {
  loadEnvironment,
  resolveCookieSecret,
} = require("../../server/config/environment");

test("production uses the configured cookie secret", () => {
  const env = {
    NODE_ENV: "production",
    COOKIE_SECRET: "example-secret-for-testing-only",
  };

  assert.equal(resolveCookieSecret(env), env.COOKIE_SECRET);
});

test("production rejects a missing cookie secret", () => {
  assert.throws(
    () => resolveCookieSecret({ NODE_ENV: "production" }),
    /COOKIE_SECRET must be configured/
  );
});

test("production rejects a whitespace-only cookie secret", () => {
  assert.throws(
    () =>
      resolveCookieSecret({
        NODE_ENV: "production",
        COOKIE_SECRET: "   ",
      }),
    /COOKIE_SECRET must be configured/
  );
});

test("development allows a random cookie secret", () => {
  const secret = resolveCookieSecret({
    NODE_ENV: "development",
  });

  assert.match(secret, /^[a-f0-9]{64}$/);
});

test("test environment allows a random cookie secret", () => {
  const secret = resolveCookieSecret({
    NODE_ENV: "test",
  });

  assert.match(secret, /^[a-f0-9]{64}$/);
});

test("configured cookie secret remains stable across configuration loads", () => {
  const env = {
    NODE_ENV: "production",
    COOKIE_SECRET: "stable-secret-for-testing-only",
  };

  const firstConfig = loadEnvironment(env);
  const secondConfig = loadEnvironment(env);

  assert.equal(firstConfig.cookieSecret, env.COOKIE_SECRET);
  assert.equal(secondConfig.cookieSecret, firstConfig.cookieSecret);
});

test("missing NODE_ENV preserves local development compatibility", () => {
  assert.match(resolveCookieSecret({}), /^[a-f0-9]{64}$/);
});

test("staging rejects a missing cookie secret", () => {
  assert.throws(
    () => resolveCookieSecret({ NODE_ENV: "staging" }),
    /COOKIE_SECRET must be configured/
  );
});
