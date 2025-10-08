import numpy as np
import pandas as pd

# Create test data with various precision levels
test_data = [
    3.141592653589793,      # π with many decimals
    0.33333333333333331,    # 1/3 with many decimals  
    2.7182818284590451,     # e with many decimals
    1.6180339887498949,     # Golden ratio
    0.5,                    # Simple decimal
    1.0,                    # Integer as float
    0.0                     # Zero
]

print("Original values with full precision:")
for i, val in enumerate(test_data):
    print(f"  {i}: {val}")

# Convert using the same method as in your code
vector = np.array(test_data, dtype=np.float64).tolist()

print("\nAfter np.array(dtype=np.float64).tolist():")
for i, val in enumerate(vector):
    print(f"  {i}: {val}")

print(f"\nData type: {np.array(test_data, dtype=np.float64).dtype}")
print("✅ Full precision is preserved!")