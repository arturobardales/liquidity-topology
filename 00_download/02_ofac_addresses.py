"""Sanctioned parties and their listed Tron and Ethereum-form addresses, from the OFAC SDN list.

Inputs:  SDN_ADVANCED.XML (OFAC SDN list, advanced format, see PROVENANCE.md)
Outputs: persistence/ofac_entity_addrs.json under the data root, party id -> sorted addresses
Usage:   python 02_ofac_addresses.py [path/to/SDN_ADVANCED.XML]

Download: https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN_ADVANCED.XML
OFAC replaces the file on every list update. The paper used the list issued on 2026-08-20.
Refuses to replace an existing output unless TOPO_OVERWRITE=1.
"""
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config

# --- Constants ---

NS       = "{https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/ADVANCED_XML}"
CURRENCY = "Digital Currency Address"            # feature types "Digital Currency Address - TRX" and so on
PREFIXES = ("T", "0x")                           # Tron addresses and Ethereum-form addresses
OUTPUT   = "persistence/ofac_entity_addrs.json"


# --- Parse ---

def keep(address):
    """Return the address in stored form, or None when it is neither Tron nor Ethereum form."""
    if not address.startswith(PREFIXES):
        return None
    # Ethereum-form addresses are listed with checksum case. Store them in lower case.
    return address.lower() if address.startswith("0x") else address


def parse(path):
    """Return the issue date and a dict party id -> sorted addresses, in list order.

    Every digital currency feature counts, whatever its currency, because some Tron
    addresses are listed under other currencies. Parties without a kept address are dropped.
    """
    feature_types = {}
    issued        = None
    parties       = {}

    for _, element in ET.iterparse(path, events=("end",)):
        tag = element.tag[len(NS):]

        if tag == "DateOfIssue":
            y, m, d = (int(element.find(NS + part).text) for part in ("Year", "Month", "Day"))
            issued  = f"{y:04d}-{m:02d}-{d:02d}"
        elif tag == "FeatureType":
            feature_types[element.get("ID")] = element.text or ""
        elif tag == "DistinctParty":
            addresses = set()
            for feature in element.iter(NS + "Feature"):
                if not feature_types.get(feature.get("FeatureTypeID"), "").startswith(CURRENCY):
                    continue
                for detail in feature.iter(NS + "VersionDetail"):
                    address = keep(detail.text or "")
                    if address:
                        addresses.add(address)
            if addresses:
                parties[element.get("FixedRef")] = sorted(addresses)
            # Free the parsed party, the file is large.
            element.clear()

    return issued, parties


# --- Main ---

def main():
    """Parse the SDN list and write the party address file."""
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else config.raw("SDN_ADVANCED.XML")
    issued, parties = parse(source)

    out = config.raw(OUTPUT)
    if out.exists() and os.environ.get("TOPO_OVERWRITE") != "1":
        raise FileExistsError(f"{out} exists, set TOPO_OVERWRITE=1 to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w") as handle:
        json.dump(parties, handle)
    print(f"SDN list issued {issued}: {len(parties)} parties, "
          f"{sum(len(v) for v in parties.values())} addresses -> {out}")


if __name__ == "__main__":
    main()
