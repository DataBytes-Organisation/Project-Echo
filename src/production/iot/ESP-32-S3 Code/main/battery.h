#pragma once

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MAX1704X.h>
#include <math.h>

#include "config.h"

// ===========================================================================
// battery.h - MAX17048 battery monitoring
// ===========================================================================

static Adafruit_MAX17048 g_battery;
static bool g_batteryAvailable = false;

// ---------------- Battery measurements ----------------

struct BatteryStatus {
    float voltage = NAN;
    float percentage = NAN;
    float chargeRate = NAN;
    bool valid = false;
};

// ---------------- Monitoring state ----------------
static BatteryStatus g_batteryStatus;
static uint32_t g_lastBatteryReadMs = 0;

// ---------------- Initialisation ----------------

inline bool initBatteryMonitor() {
    g_batteryAvailable = false;

    if (!BATTERY_MONITOR_ENABLED) {
        Serial.println("[battery] Monitoring disabled");
        return false;
    }

    Serial.println("[battery] Initialising MAX17048");

    g_batteryAvailable = g_battery.begin(&Wire);

    if (!g_batteryAvailable) {
        Serial.println("[battery] MAX17048 not detected");
        return false;
    }

    // allow measurements to settle following sensor reset
    delay(BATTERY_SETTLE_TIME_MS);

    Serial.println("[battery] MAX17048 initialised");

    return true;
}

// ---------------- Battery readings ----------------

inline BatteryStatus readBatteryStatus() {
    BatteryStatus status;

    if (!g_batteryAvailable) {
        return status;
    }

    status.voltage = g_battery.cellVoltage();
    status.percentage = g_battery.cellPercent();
    status.chargeRate = g_battery.chargeRate();

    status.valid =
        isfinite(status.voltage) &&
        isfinite(status.percentage) &&
        status.voltage > 0.0f &&
        status.percentage >= 0.0f &&
        status.percentage <= 100.0f;

    return status;
}

// ---------------- Debug logging ----------------

inline void logBatteryStatus(const BatteryStatus& status) {
    if (!status.valid) {
        Serial.println("[battery] Invalid or unavailable reading");
        return;
    }

    Serial.printf(
        "[battery] Voltage: %.3f V | Charge: %.1f %%",
        status.voltage,
        status.percentage
    );

    if (isfinite(status.chargeRate)) {
        Serial.printf(" | Rate: %.2f %%/hr", status.chargeRate);
    } else {
        Serial.print(" | Rate: unavailable");
    }

    Serial.println();
}

// ---------------- Periodic monitoring ----------------

// Update battery measurements when the configured interval passes (called from main loop)
static inline void updateBatteryMonitor() {
    if (!g_batteryAvailable) {
        return;
    }

    if (millis() - g_lastBatteryReadMs < BATTERY_READ_INTERVAL_MS) {
        return;
    }

    g_lastBatteryReadMs = millis();

    g_batteryStatus = readBatteryStatus();
    logBatteryStatus(g_batteryStatus);
}

// Return the most recently stored battery measurements.
static inline const BatteryStatus& getBatteryStatus() {
    return g_batteryStatus;
}

// Initialise monitoring and retrieve the first measurement.
static inline bool startBatteryMonitor() {
    if (!initBatteryMonitor()) {
        return false;
    }

    g_batteryStatus = readBatteryStatus();
    logBatteryStatus(g_batteryStatus);
    g_lastBatteryReadMs = millis();

    return true;
}