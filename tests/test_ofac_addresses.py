"""Tests for 00_download/02_ofac_addresses.py.

Inputs: none (a small OFAC advanced XML written to a temporary directory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
SCRIPT   = CODE_DIR / "00_download" / "02_ofac_addresses.py"
spec     = importlib.util.spec_from_file_location("ofac_addresses_script", SCRIPT)
ofac     = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ofac)

TRON = "TNiq9AXBp9EjUqhDhrwrfvAA8U3GUQZH81"
XML  = f"""<?xml version="1.0" encoding="utf-8"?>
<Sanctions xmlns="https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/ADVANCED_XML">
  <DateOfIssue CalendarTypeID="1"><Year>2026</Year><Month>8</Month><Day>20</Day></DateOfIssue>
  <ReferenceValueSets>
    <FeatureTypeValues>
      <FeatureType ID="1">Digital Currency Address - TRX</FeatureType>
      <FeatureType ID="2">Digital Currency Address - ETH</FeatureType>
      <FeatureType ID="3">Digital Currency Address - XBT</FeatureType>
      <FeatureType ID="4">Website</FeatureType>
    </FeatureTypeValues>
  </ReferenceValueSets>
  <DistinctParties>
    <DistinctParty FixedRef="20">
      <Profile ID="20">
        <Feature ID="1" FeatureTypeID="1"><FeatureVersion><VersionDetail>{TRON}</VersionDetail></FeatureVersion></Feature>
        <Feature ID="2" FeatureTypeID="2"><FeatureVersion><VersionDetail>0xAbCd</VersionDetail></FeatureVersion></Feature>
        <Feature ID="3" FeatureTypeID="3"><FeatureVersion><VersionDetail>1BitcoinAddress</VersionDetail></FeatureVersion></Feature>
        <Feature ID="4" FeatureTypeID="4"><FeatureVersion><VersionDetail>Tsite.example</VersionDetail></FeatureVersion></Feature>
      </Profile>
    </DistinctParty>
    <DistinctParty FixedRef="7">
      <Profile ID="7">
        <Feature ID="5" FeatureTypeID="3"><FeatureVersion><VersionDetail>TXbtListedTronAddress</VersionDetail></FeatureVersion></Feature>
      </Profile>
    </DistinctParty>
    <DistinctParty FixedRef="9">
      <Profile ID="9">
        <Feature ID="6" FeatureTypeID="3"><FeatureVersion><VersionDetail>bc1only</VersionDetail></FeatureVersion></Feature>
      </Profile>
    </DistinctParty>
  </DistinctParties>
</Sanctions>
"""


class OfacTest(unittest.TestCase):
    """Parties map to their listed Tron and Ethereum-form addresses."""

    def setUp(self):
        self.tmp  = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "SDN_ADVANCED.XML"
        self.path.write_text(XML)

    def tearDown(self):
        self.tmp.cleanup()

    def test_parties_and_addresses(self):
        """Digital currency addresses starting with T or 0x are kept, 0x lowercased, in party order."""
        issued, parties = ofac.parse(self.path)
        self.assertEqual(issued, "2026-08-20")
        self.assertEqual(parties, {"20": ["0xabcd", TRON], "7": ["TXbtListedTronAddress"]})
        self.assertEqual(list(parties), ["20", "7"])


if __name__ == "__main__":
    unittest.main()
