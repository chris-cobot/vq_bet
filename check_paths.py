"""Check Python's search paths"""
import sys
import os

print("Current Working Directory:")
print(f"  {os.getcwd()}\n")

print("Python's Module Search Path (sys.path):")
for i, path in enumerate(sys.path):
    print(f"  {i}: {path}")

print("\n" + "=" * 60)
print("Can Python find 'examples'?")
print("=" * 60)

# Check if examples can be imported
try:
    import examples
    print("✅ SUCCESS: 'examples' module found!")
    print(f"   Location: {examples.__file__}")
except ModuleNotFoundError as e:
    print(f"❌ FAILED: {e}")
    print("\nWhy? Because Python looks in sys.path, and")
    print(f"'/home/chrislai/testing/vq_bet_official/' is NOT in sys.path!")


