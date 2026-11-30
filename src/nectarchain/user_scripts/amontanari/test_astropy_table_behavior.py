#!/usr/bin/env python
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits
from astropy.table import Table

print(f"Python version: {sys.version.split()[0]}")
try:
    import astropy

    print(f"Astropy version: {astropy.__version__}")
except ImportError:
    print("Astropy not installed")
    sys.exit(1)

# Test 1: Try creating table from array
print("\n=== Test 1: BinTableHDU from array ===")
try:
    data = np.array([1, 2, 3]).astype(np.int64)
    table = Table()
    table["array"] = data
    hdu = fits.BinTableHDU(table)
    print(f"✓ BinTableHDU created from array")
except Exception as e:
    print(f"✗ BinTableHDU created from array failed: {type(e).__name__}: {e}")

# Test 2: Try creating table from 2D array
print("\n=== Test 2: ImageHDU from 2D array ===")
try:
    data = np.array([[1, 2, 3], [1, 2, 3]]).astype(np.int64)
    hdu = fits.ImageHDU(data)
    print(f"✓ ImageHDU created from 2D array")
except Exception as e:
    print(f"✗ ImageHDU created from 2D array failed: {type(e).__name__}: {e}")

# Test 3: Try creating table from dict
print("\n=== Test 3: BinTableHDU from dict ===")
try:
    data = {}
    data["array"] = np.array([[1, 2, 3], [1, 2, 3]]).astype(np.int64)
    table = Table(data)
    hdu = fits.BinTableHDU(table)
    print(f"✓ BinTableHDU created from dict")
except Exception as e:
    print(f"✗ BinTableHDU created from dict failed: {type(e).__name__}: {e}")

# Test 4: Try creating BinTableHDU directly from astropy Table
print("\n=== Test 4: BinTableHDU from dict ===")
try:
    table = Table({"array": np.array([[1, 2, 3], [1, 2, 3]]).astype(np.int64)})
    hdu = fits.BinTableHDU(table)
    print(f"✓ BinTableHDU created from Table")
except Exception as e:
    print(f"✗ BinTableHDU created from Table failed: {type(e).__name__}: {e}")

# Test 5: Try creating table from float
print("\n=== Test 5: BinTableHDU from float ===")
try:
    content = 1
    table = Table(np.array([content]))
    hdu = fits.BinTableHDU(table)
    print(f"✓ BinTableHDU created from float")
except Exception as e:
    print(f"✗ BinTableHDU created from float failed: {type(e).__name__}: {e}")

# Test 6: Try creating a Table from dict with object() with fallback chain
print("\n=== Test 6: BinTableHDU from dict with object() ===")
try:
    data = Table()
    content = {"key": object()}
    data["TEST"] = content
    hdu = fits.BinTableHDU(data)
    print(f"✓ Direct column assignment succeeded")
except Exception as e:
    print(f"✗ Direct column assignment failed: {type(e).__name__}: {e}")
    print("  Trying fallback: Table(content)...")
    try:
        data = Table(content)
        hdu = fits.BinTableHDU(data)
        print(f"  ✓ Fallback to Table(content) succeeded")
    except Exception as e2:
        print(f"  ✗ Fallback also failed: {type(e2).__name__}: {e2}")
        print("  Trying last resort: Table with str(content)...")
        try:
            data = Table({"TEST": [str(content)]})
            hdu = fits.BinTableHDU(data)
            print(f"  ✓ Last resort (string representation) succeeded")
        except Exception as e3:
            print(f"  ✗ Last resort failed: {type(e3).__name__}: {e3}")

print("\n=== All tests completed ===")
