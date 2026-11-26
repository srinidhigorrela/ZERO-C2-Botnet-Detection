import unittest
import pandas as pd

class TestTrafficIntelligence(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv("data/ctu13_scenario9_sample.csv")

    def test_protocol_filter(self):
        """Verify protocol filtering logic covers expected transport protocols."""
        tcp_flows = self.df[self.df["Proto"] == "tcp"]
        udp_flows = self.df[self.df["Proto"] == "udp"]
        icmp_flows = self.df[self.df["Proto"] == "icmp"]
        self.assertGreater(len(tcp_flows), 0)
        self.assertGreater(len(udp_flows), 0)
        self.assertGreater(len(icmp_flows), 0)
        # tcp + udp + icmp cover the vast majority; other minor protocols (arp, igmp, rtp, rtcp) exist
        major_count = len(tcp_flows) + len(udp_flows) + len(icmp_flows)
        self.assertGreater(major_count / len(self.df), 0.99)  # >99% coverage

    def test_port_filtering(self):
        """Verify port search logic for known C2 channels."""
        port80_c2 = self.df[(self.df["Dport"].astype(str) == "80") & (self.df["Target"] == 1)]
        port6667_c2 = self.df[(self.df["Dport"].astype(str) == "6667") & (self.df["Target"] == 1)]
        self.assertGreater(len(port80_c2), 0)
        self.assertGreater(len(port6667_c2), 0)

    def test_forensic_summary_export_schema(self):
        """Verify export CSV contains all required NetFlow schema attributes."""
        expected_cols = {
            "Dur", "Proto", "Sport", "Dir", "Dport", "State",
            "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes", "Target"
        }
        self.assertTrue(expected_cols.issubset(set(self.df.columns)))
        self.assertEqual(len(self.df), 47934)

if __name__ == "__main__":
    unittest.main()
