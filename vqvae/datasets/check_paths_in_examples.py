"""Check Python's search paths when running from examples/ directory"""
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
    # from examples.dataset import get_relay_kitchen_train_val
    import examples
    print("✅ SUCCESS: 'examples' module found!")
    print(f"   Location: {examples.__file__ if hasattr(examples, '__file__') else 'Package'}")
except ModuleNotFoundError as e:
    print(f"❌ FAILED: {e}")
    print("\nWhy? When you run 'python examples/pretrain_vqvae.py',")
    print("Python adds 'examples/' directory to sys.path, NOT the parent!")
    print(f"\nNotice sys.path[0] is: {sys.path[0]}")
    print(f"This is the directory containing the script!")


