// battery_logger.ino
// Battery discharge logger: Arduino UNO R4 + INA260 (I2C) + DS18B20 on D2.
// Sends one CSV row per second over USB. Lines that start with '#' are messages, not data.
// Commands at 115200 baud:  S = start,  X = stop.
// The Arduino cannot switch the load. When it says so, turn the load switch OFF yourself.

#include <Wire.h>
#include <Adafruit_INA260.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// ---- settings ----
const float CAP_REF_AH  = 2.2;    // reference capacity: label value, or your own first measurement
const float V_CUTOFF    = 2.7;    // stop voltage
const float T_MAX_C     = 50.0;   // stop temperature
const float V_MIN_START = 4.0;    // the cell must be charged to at least this
const float I_ON_A      = 0.05;   // above this, the load counts as connected
const unsigned long LOG_MS = 1000;  // one reading per second

Adafruit_INA260 ina;
OneWire oneWire(2);
DallasTemperature ds(&oneWire);

enum State { IDLE, RUNNING, STOP_NOW };
State state = IDLE;

bool inaOk = false;
bool loadSeen = false;   // current has flowed at least once
bool complete = false;   // the discharge reached 2.7 V
int lowCount = 0, hotCount = 0, offCount = 0;
float ahOut = 0.0;
unsigned long tStart = 0, tLast = 0, tMsg = 0;

float readTemp() {
  float t = ds.getTempCByIndex(0);   // result of the conversion started one second ago
  ds.requestTemperatures();          // start the next one
  return (t <= -100.0) ? NAN : t;    // -127 means the probe is not connected
}

void finishTest(const char* reason) {
  Serial.print(F("# Test ended: "));
  Serial.println(reason);
  Serial.print(F("# Capacity delivered: "));
  Serial.print(ahOut, 3);
  Serial.println(F(" Ah"));
  if (complete) {
    float soh = 100.0 * ahOut / CAP_REF_AH;
    const char* band = "below 60 % (worn)";
    if (soh >= 80.0)      band = "80-100 % (healthy)";
    else if (soh >= 60.0) band = "60-80 % (aged)";
    Serial.print(F("# SOH estimate: "));
    Serial.print(soh, 1);
    Serial.println(F(" %"));
    Serial.print(F("# SOH band: "));
    Serial.println(band);
  } else {
    Serial.println(F("# The discharge was not complete, so there is no SOH band for this run."));
  }
  Serial.println(F("#DONE"));
  state = IDLE;
}

void startTest() {
  float v = ina.readBusVoltage() / 1000.0;
  if (v < V_MIN_START) {
    Serial.print(F("# Cell reads "));
    Serial.print(v, 2);
    Serial.println(F(" V. Charge it to 4.0 V or more, and keep the load switch OFF when you start."));
    Serial.println(F("#DONE"));
    return;
  }
  ahOut = 0.0;
  loadSeen = false;
  complete = false;
  lowCount = hotCount = offCount = 0;
  state = RUNNING;
  Serial.println(F("# Logging started. Turn the load switch ON now."));
  Serial.println(F("time_s,voltage_V,current_A,temp_C,ah_out,soc_est_pct,state"));
  tStart = tLast = millis();
}

void setup() {
  Serial.begin(115200);
  inaOk = ina.begin();
  if (inaOk) {
    ina.setAveragingCount(INA260_COUNT_64);
    ina.setCurrentConversionTime(INA260_TIME_1_1_ms);
    ina.setVoltageConversionTime(INA260_TIME_1_1_ms);
  }
  ds.begin();
  ds.setWaitForConversion(false);
  ds.requestTemperatures();
}

void loop() {
  if (!inaOk) {
    if (millis() - tMsg >= 2000) {
      tMsg = millis();
      Serial.println(F("# ERROR: INA260 not found. Check VCC, GND, SDA and SCL, then reset the board."));
    }
    return;
  }

  if (Serial.available()) {
    char c = Serial.read();
    if ((c == 'S' || c == 's') && state == IDLE) startTest();
    else if ((c == 'X' || c == 'x') && state != IDLE) finishTest("stopped by you");
  }

  if (state == IDLE) {
    if (millis() - tMsg >= 5000) {
      tMsg = millis();
      Serial.println(F("# Ready. Keep the load switch OFF and send S to start."));
    }
    return;
  }

  unsigned long now = millis();
  if (now - tLast < LOG_MS) return;
  float dt = (now - tLast) / 1000.0;
  tLast = now;

  float v = ina.readBusVoltage() / 1000.0;      // V
  float i = fabs(ina.readCurrent()) / 1000.0;   // A (sign ignored, so IN+/IN- swapped still works)
  if (i < 0.02) i = 0.0;                        // ignore sensor noise when the switch is off
  float t = readTemp();

  ahOut += i * dt / 3600.0;                     // coulomb counting
  float soc = 100.0 * (1.0 - ahOut / CAP_REF_AH);
  if (soc < 0.0) soc = 0.0;

  bool on = (i > I_ON_A);
  if (on) loadSeen = true;

  Serial.print((now - tStart) / 1000.0, 0); Serial.print(',');
  Serial.print(v, 3);     Serial.print(',');
  Serial.print(i, 3);     Serial.print(',');
  Serial.print(t, 1);     Serial.print(',');
  Serial.print(ahOut, 4); Serial.print(',');
  Serial.print(soc, 1);   Serial.print(',');
  Serial.println(state == STOP_NOW ? F("STOP_NOW") : (loadSeen ? F("DISCHARGE") : F("WAITING")));

  if (state == RUNNING) {
    // each condition must hold for a few readings in a row, so one noisy sample cannot end the test
    lowCount = (on && v <= V_CUTOFF) ? lowCount + 1 : 0;
    hotCount = (!isnan(t) && t >= T_MAX_C) ? hotCount + 1 : 0;
    offCount = (loadSeen && !on) ? offCount + 1 : 0;

    if (lowCount >= 3) {
      complete = true;
      state = STOP_NOW;
      offCount = 0;
      Serial.println(F("# 2.7 V reached. !!! TURN THE LOAD SWITCH OFF NOW !!!"));
    } else if (hotCount >= 3) {
      state = STOP_NOW;
      offCount = 0;
      Serial.println(F("# 50 C reached. !!! TURN THE LOAD SWITCH OFF NOW !!!"));
    } else if (offCount >= 5) {
      finishTest("current stopped before 2.7 V (switch off, blown fuse or loose wire)");
    }
  } else {  // STOP_NOW: keep logging and keep warning until the current really stops
    if (on) {
      offCount = 0;
      Serial.println(F("# !!! TURN THE LOAD SWITCH OFF NOW !!!"));
    } else if (++offCount >= 2) {
      finishTest(complete ? "full discharge to 2.7 V" : "stopped at 50 C");
    }
  }
}
