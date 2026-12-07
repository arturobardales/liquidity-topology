"""Tron address conversion.

Inputs:  a Tron base58 address such as one listed by OFAC
Outputs: b58hex, the 0x form used in the transfer logs
Usage:   from common import tron, then tron.b58hex("T...")
"""

# --- Constants ---

BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


# --- Conversion ---

def b58hex(address):
    """Return the Tron base58 address as 0x, 24 zeros and the 20-byte hex (the topic form)."""
    # Decode base58 to an integer, then keep the 20 address bytes.
    # Drop the 0x41 prefix and the 4 checksum bytes.
    value = 0
    for char in address:
        value = value * 58 + BASE58.index(char)
    return "0x" + "0" * 24 + value.to_bytes(25, "big")[1:21].hex()
