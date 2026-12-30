"""OPC UA server for the battery digital twin (optional add-on for rig_to_cloud.py and charge_to_cloud.py).

Install once:   pip install asyncua
Endpoint:       opc.tcp://localhost:4840/battery_twin/     (anonymous, no security: local demo only)
Open it with an OPC UA client such as UaExpert:  Objects -> BatteryTwin

If asyncua is missing or the port is busy, the server switches itself off with a message and the
CSV saving and AWS sending carry on as normal.
"""
import math

from rig_twin_engine import Twin, ocv_to_soc, band, R0_OHM, I_ON_A

ENDPOINT  = "opc.tcp://0.0.0.0:4840/battery_twin/"
NAMESPACE = "http://battery-twin.local"


class OpcUaTwin:
    def __init__(self):
        self.ok = False
        self.server = None
        self.node = {}
        self.twin = Twin()
        self.errors = 0

    def start(self, test_id=""):
        try:
            from asyncua.sync import Server
            self.server = Server()
            self.server.set_endpoint(ENDPOINT)
            self.server.set_server_name("Battery Digital Twin")
            idx = self.server.register_namespace(NAMESPACE)
            obj = self.server.nodes.objects.add_object(idx, "BatteryTwin")
            for name in ("Voltage_V", "Current_A", "Temperature_C", "Charge_Ah", "Power_W",
                         "SOC_Physics_pct", "Elapsed_s"):
                self.node[name] = obj.add_variable(idx, name, 0.0)
            self.node["SOH_Percent"] = obj.add_variable(idx, "SOH_Percent", -1.0)   # -1 = not available
            for name, init in (("Mode", "NO DATA"), ("SOH_Range", "collecting"),
                               ("LoggerState", ""), ("TestId", str(test_id))):
                self.node[name] = obj.add_variable(idx, name, init)
            self.server.start()
            self.ok = True
            print("OPC UA: server running at opc.tcp://localhost:4840/battery_twin/")
        except Exception as e:
            self.ok = False
            print(f"OPC UA: not available ({e}). Continuing without it.")

    def _write(self, values):
        for name, val in values.items():
            if isinstance(val, float):
                if math.isnan(val) or math.isinf(val):
                    continue                      # e.g. temperature probe not connected
                val = round(val, 4)
            self.node[name].write_value(val)

    def _fail(self, e):
        self.errors += 1
        if self.errors >= 3:
            self.ok = False
            print(f"OPC UA: switched off after errors ({e})")

    def update_discharge(self, t_s, v, i, temp, ah, state=""):
        if not self.ok:
            return
        try:
            out = self.twin.update({"time_s": t_s, "voltage": v, "current": i, "temp": temp,
                                    "ah_out": ah, "state": state})
            rep = self.twin.report if self.twin.finished else None
            soh = rep["soh"] if (rep and rep.get("soh") is not None) else None
            mode = "FINISHED" if self.twin.finished else ("DISCHARGING" if i > I_ON_A else "RESTING")
            if soh is not None:
                soh_range = band(soh)
            else:
                soh_range = "collecting" if mode == "DISCHARGING" else "available after a discharge"
            self._write({"Voltage_V": float(v), "Current_A": float(i), "Temperature_C": float(temp),
                         "Charge_Ah": float(ah), "Power_W": float(v * i), "Elapsed_s": float(t_s),
                         "SOC_Physics_pct": float(out["soc_pct"]),
                         "SOH_Percent": float(soh) if soh is not None else -1.0,
                         "SOH_Range": soh_range, "Mode": mode, "LoggerState": str(state)})
        except Exception as e:
            self._fail(e)

    def update_charge(self, t_s, v, i, temp, ah, state=""):
        if not self.ok:
            return
        try:
            soc = ocv_to_soc(v - max(i, 0.0) * R0_OHM)
            mode = "CHARGING" if i > I_ON_A else "RESTING"
            self._write({"Voltage_V": float(v), "Current_A": float(i), "Temperature_C": float(temp),
                         "Charge_Ah": float(ah), "Power_W": float(v * i), "Elapsed_s": float(t_s),
                         "SOC_Physics_pct": float(soc), "SOH_Percent": -1.0,
                         "SOH_Range": "available during a discharge", "Mode": mode,
                         "LoggerState": str(state)})
        except Exception as e:
            self._fail(e)

    def stop(self):
        if self.server is not None:
            try:
                self.server.stop()
            except Exception:
                pass
