"""Test the actual import that Hydra tries to do"""
import sys
import os

print("=" * 60)
print("Testing Actual Hydra Import")
print("=" * 60)
print(f"\nCurrent Working Directory: {os.getcwd()}")
print(f"\nPython's sys.path[0]: {sys.path[0]}")
print(f"(This is the directory containing this script)")

print("\n" + "=" * 60)
print("Attempting: from examples.dataset import get_relay_kitchen_train_val")
print("=" * 60)

try:
    from examples.dataset import get_relay_kitchen_train_val
    print("✅ SUCCESS!")
except ModuleNotFoundError as e:
    print(f"❌ FAILED: {e}")
    print("\nWhy it fails:")
    print(f"  - Script is in: /home/chrislai/testing/vq_bet_official/examples/")
    print(f"  - Python adds this to sys.path[0]")
    print(f"  - Python looks for 'examples/dataset.py' starting from sys.path[0]")
    print(f"  - It tries: {sys.path[0]}/examples/dataset.py")
    print(f"  - But that would be: .../examples/examples/dataset.py ❌")
    print(f"  - The actual file is at: .../examples/dataset.py")
    print("\nSolution: Add parent directory to PYTHONPATH!")


