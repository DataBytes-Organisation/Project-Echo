#pragma once

//================================================================
// Safe template for src/production/iot/ESP-32-S3 Code/main/secrets.h.
//
// Copy this file to `secrets.h`, then replace the placeholders with values for
// your own board and network. `secrets.h` is excluded from Git
// Keep string values in double quotes, keep MQTT_PORT unquoted
//================================================================

// ---------------------------------------------------------------
// Wi-Fi (runtime requirement when SKIP_MQTT is 0 in config.h)
// ---------------------------------------------------------------

// SSID shown by your router/access point.
#define WIFI_SSID "REPLACE_WITH_YOUR_WIFI_SSID"

// The password configured on that wifi network. 
#define WIFI_PASSWORD "REPLACE_WITH_YOUR_WIFI_PASSWORD"

// ---------------------------------------------------------------
// MQTT (runtime requirements when SKIP_MQTT is 0 in config.h)
// ---------------------------------------------------------------

// Broker hostname or IPv4 address only; do not include mqtt:// or a port.
// Obtain this from the MQTT broker administrator or hosting provider.
// The current firmware supports plaintext, anonymous MQTT only at this point
#define MQTT_BROKER "broker.example.com"

// Plain MQTT TCP port as an unquoted decimal integer. 1883 is conventional;
// use the port supplied by the broker
#define MQTT_PORT 1883

// Publish topic as a quoted string. It must match the topic subscribed to by
// the receiving Echo Engine; obtain it from that services configuration.
#define MQTT_TOPIC "REPLACE_WITH_YOUR_MQTT_TOPIC"

// ---------------------------------------------------------------
// Device identification
// ---------------------------------------------------------------

// Stable, unique sensor identifier included in every JSON payload and used as
// the MQTT client-ID prefix. Assign this from your deployment/device register.
// Use a short JSON-safe value (letters, digits, hyphens or underscores).
#define SENSOR_ID "REPLACE_WITH_UNIQUE_SENSOR_ID"

// ---------------------------------------------------------------
// Fixed microphone geographic location (WGS84 decimal degrees)
// ---------------------------------------------------------------

// Latitude: -90.0f to 90.0f; south is negative. Obtain it from a surveyed
// installation location or a trusted GPS/map reading. Keep the `f` suffix.
#define FIXED_LAT 0.0f

// Longitude: -180.0f to 180.0f; west is negative. Obtain it from the same
// source as latitude. Keep the `f` suffix.
#define FIXED_LON 0.0f

// Optional altitude in metres above sea level. Obtain it from a site survey,
// GPS, or elevation map. If omitted, main.ino falls back to 0.0f (sea level).
#define FIXED_ALT 0.0f
