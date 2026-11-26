import unittest
import pandas as pd
import numpy as np

def assign_alert_id(idx):
    """Generates a stable, deterministic synthetic alert ID from index."""
    return f"ALT-{int(idx):05d}"

def calculate_severity(probability):
    """
    Categorizes threat severity based on defined probability thresholds:
      - CRITICAL: >= 0.90 (90%+)
      - HIGH:     >= 0.75 and < 0.90 (75% - 89.9%)
      - MEDIUM:   >= 0.50 and < 0.75 (50% - 74.9%)
      - LOW:      < 0.50 (< 50%)
    """
    if probability >= 0.90:
        return "CRITICAL"
    elif probability >= 0.75:
        return "HIGH"
    elif probability >= 0.50:
        return "MEDIUM"
    else:
        return "LOW"

def filter_alerts(df, severity="All", status="All", search_query=""):
    """Applies multi-criteria filtering to the alerts DataFrame."""
    filtered = df.copy()

    if severity != "All":
        filtered = filtered[filtered["Severity"] == severity]

    if status != "All":
        filtered = filtered[filtered["Status"] == status]

    if search_query:
        q = str(search_query).strip().lower()
        match_id = filtered["Alert_ID"].astype(str).str.lower().str.contains(q)
        match_proto = filtered["Proto"].astype(str).str.lower().str.contains(q)
        match_dport = filtered["Dport"].astype(str).str.lower().str.contains(q)
        filtered = filtered[match_id | match_proto | match_dport]

    return filtered

class TestAlertTriage(unittest.TestCase):

    def test_alert_id_determinism(self):
        """Verify that Alert IDs are strictly deterministic and unique for indices."""
        self.assertEqual(assign_alert_id(0), "ALT-00000")
        self.assertEqual(assign_alert_id(42), "ALT-00042")
        self.assertEqual(assign_alert_id(9999), "ALT-09999")
        self.assertEqual(assign_alert_id(47934), "ALT-47934")

        # Test on array of indices
        indices = [105, 2030, 44001, 105]
        ids = [assign_alert_id(i) for i in indices]
        self.assertEqual(ids[0], ids[3])
        self.assertEqual(ids[1], "ALT-02030")

    def test_severity_threshold_boundaries(self):
        """Verify strict boundaries for CRITICAL, HIGH, MEDIUM, and LOW severity."""
        # CRITICAL: >= 0.90
        self.assertEqual(calculate_severity(1.00), "CRITICAL")
        self.assertEqual(calculate_severity(0.95), "CRITICAL")
        self.assertEqual(calculate_severity(0.90), "CRITICAL")

        # HIGH: >= 0.75 and < 0.90
        self.assertEqual(calculate_severity(0.8999), "HIGH")
        self.assertEqual(calculate_severity(0.80), "HIGH")
        self.assertEqual(calculate_severity(0.75), "HIGH")

        # MEDIUM: >= 0.50 and < 0.75
        self.assertEqual(calculate_severity(0.7499), "MEDIUM")
        self.assertEqual(calculate_severity(0.60), "MEDIUM")
        self.assertEqual(calculate_severity(0.50), "MEDIUM")

        # LOW: < 0.50
        self.assertEqual(calculate_severity(0.4999), "LOW")
        self.assertEqual(calculate_severity(0.20), "LOW")
        self.assertEqual(calculate_severity(0.00), "LOW")

    def test_filter_logic(self):
        """Verify severity, status, and search query filtering."""
        data = {
            "Alert_ID": ["ALT-00001", "ALT-00002", "ALT-00003", "ALT-00004"],
            "C2_Probability": [0.95, 0.82, 0.65, 0.40],
            "Severity": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
            "Status": ["New", "Investigating", "Resolved", "New"],
            "Proto": ["tcp", "udp", "tcp", "icmp"],
            "Dport": ["6667", "53", "80", "0"]
        }
        df = pd.DataFrame(data)

        # 1. Severity filter
        crit = filter_alerts(df, severity="CRITICAL")
        self.assertEqual(len(crit), 1)
        self.assertEqual(crit.iloc[0]["Alert_ID"], "ALT-00001")

        # 2. Status filter
        inv = filter_alerts(df, status="Investigating")
        self.assertEqual(len(inv), 1)
        self.assertEqual(inv.iloc[0]["Alert_ID"], "ALT-00002")

        # 3. Search filter by Port
        port80 = filter_alerts(df, search_query="80")
        self.assertEqual(len(port80), 1)
        self.assertEqual(port80.iloc[0]["Alert_ID"], "ALT-00003")

        # 4. Search filter by Alert ID
        alt4 = filter_alerts(df, search_query="ALT-00004")
        self.assertEqual(len(alt4), 1)
        self.assertEqual(alt4.iloc[0]["Severity"], "LOW")

    def test_session_state_triage_store_simulation(self):
        """Simulate Streamlit session state store persistence across operations."""
        session_store = {}

        alert_id = "ALT-00123"

        # Initial lookup
        triage = session_store.get(alert_id, {"status": "New", "notes": ""})
        self.assertEqual(triage["status"], "New")
        self.assertEqual(triage["notes"], "")

        # Analyst updates status and adds investigation notes
        session_store[alert_id] = {
            "status": "Investigating",
            "notes": "Verified suspicious IRC beaconing to port 6667."
        }

        # Simulated subsequent rerun lookup
        updated_triage = session_store.get(alert_id)
        self.assertEqual(updated_triage["status"], "Investigating")
        self.assertIn("IRC beaconing", updated_triage["notes"])

        # Analyst marks as resolved
        session_store[alert_id]["status"] = "Resolved"
        self.assertEqual(session_store[alert_id]["status"], "Resolved")

if __name__ == "__main__":
    unittest.main()
