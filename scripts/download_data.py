#!/usr/bin/env python
"""Download + verify the PaySim dataset (thin wrapper around the package CLI)."""

from __future__ import annotations

import sys

from ghostwire.data.download import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
