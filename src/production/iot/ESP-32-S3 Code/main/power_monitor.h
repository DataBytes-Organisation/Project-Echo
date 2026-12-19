#pragma once

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <math.h>

#include "config.h"

// ===========================================================================
// power_monitor.h - INA219 current and power consumption monitoring
// ===========================================================================

// ---------------- Power measurements ----------------
struct PowerStatus {
  float busVoltage = NAN;
  float shuntVoltage = NAN;
  float current = NAN;
  float power = NAN;
  bool valid = false;
};

// ---------------- Monitoring state ----------------
static Adafruit_INA219 g_ina219(INA219_I2C_ADDRESS);
static bool g_powerMonitorAvailable = false;
static PowerStatus g_powerStatus;
static uint32_t g_lastPowerReadMs = 0;

// ---------------- Power readings ----------------
// Retrieve and validate measurements from the INA219
static inline PowerStatus readPowerStatus() {
  PowerStatus status;

  if (!g_powerMonitorAvailable) {
    return status;
  }

  status.busVoltage = g_ina219.getBusVoltage_V();
  bool success = g_ina219.success();

  status.shuntVoltage = g_ina219.getShuntVoltage_mV();
  success &= g_ina219.success();

  status.current = g_ina219.getCurrent_mA();
  success &= g_ina219.success();

  status.power = g_ina219.getPower_mW();
  success &= g_ina219.success();

  status.valid =
      success &&
      isfinite(status.busVoltage) &&
      isfinite(status.shuntVoltage) &&
      isfinite(status.current) &&
      isfinite(status.power) &&
      status.busVoltage >= 0.0f &&
      status.busVoltage <= 26.0f;

  return status;
}

// ---------------- Debug logging ----------------
static inline void logPowerStatus(const PowerStatus& status) {
  if (!status.valid) {
    Serial.println("[power] Invalid or unavailable reading");
    return;
  }

  Serial.printf(
      "[power] Bus: %.3f V | Shunt: %.3f mV | "
      "Current: %.2f mA | Power: %.2f mW\n",
      status.busVoltage,
      status.shuntVoltage,
      status.current,
      status.power
  );
}

// ---------------- Initialisation ----------------
// Initialise the INA219 and retrieve the first measurement
static inline bool startPowerMonitor() {
  g_powerMonitorAvailable = false;
  g_powerStatus = PowerStatus{};
  g_lastPowerReadMs = 0;

  if (!POWER_MONITOR_ENABLED) {
    Serial.println("[power] Monitoring disabled");
    return false;
  }

  Serial.println("[power] Initialising INA219");

  if (!g_ina219.begin(&Wire)) {
    Serial.println("[power] INA219 not detected");
    return false;
  }

  // Standard calibration for a 0.1 ohm shunt resistor
  g_ina219.setCalibration_32V_2A();

  if (!g_ina219.success()) {
    Serial.println("[power] INA219 calibration failed");
    return false;
  }

  g_powerMonitorAvailable = true;

  Serial.println("[power] INA219 initialised");

  g_powerStatus = readPowerStatus();
  logPowerStatus(g_powerStatus);
  g_lastPowerReadMs = millis();

  return true;
}

// ---------------- Periodic monitoring ----------------
// Update power measurements when the configured interval has elapsed
static inline void updatePowerMonitor() {
  if (!g_powerMonitorAvailable) {
    return;
  }

  if (millis() - g_lastPowerReadMs < POWER_READ_INTERVAL_MS) {
    return;
  }

  g_lastPowerReadMs = millis();

  g_powerStatus = readPowerStatus();
  logPowerStatus(g_powerStatus);
}

// return the most recently stored power measurements
static inline const PowerStatus& getPowerStatus() {
  return g_powerStatus;
}
