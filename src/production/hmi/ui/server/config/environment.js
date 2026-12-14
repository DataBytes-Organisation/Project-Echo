
const crypto = require("node:crypto");

function resolveCookieSecret(env = process.env) {
  if (env.COOKIE_SECRET && env.COOKIE_SECRET.trim()) {
    return env.COOKIE_SECRET;
  }

  const nodeEnv = env.NODE_ENV || "development";

  if (nodeEnv !== "development" && nodeEnv !== "test") {
    throw new Error(
      "COOKIE_SECRET must be configured outside development and test environments."
    );
  }

  return crypto.randomBytes(32).toString("hex");
}

function loadEnvironment(env = process.env) {
  return {
    port: Number(env.PORT || 3000),
    apiHost: env.API_HOST || "localhost",
    apiPort: Number(env.API_PORT || 9000),
    clientUrl: env.CLIENT_URL || "http://localhost:3000",
    cookieSecret: resolveCookieSecret(env),
    redisHost: env.REDIS_HOST || "localhost",
    redisPort: Number(env.REDIS_PORT || 6379),
    mongodbUri: env.MONGODB_URI || `mongodb://${env.DB_HOST || "localhost"}:27017`,
    userMongodbUri: env.USER_MONGODB_URI,
  };
}

module.exports = { loadEnvironment, resolveCookieSecret };
