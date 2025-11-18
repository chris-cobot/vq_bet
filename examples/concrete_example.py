"""
Concrete Example: A single action going through the VQ-VAE
This shows actual numbers to make the concept crystal clear.
"""

import numpy as np

print("=" * 80)
print("CONCRETE EXAMPLE: Single Action Through VQ-VAE")
print("=" * 80)

# Step 1: Input action
print("\n" + "─" * 80)
print("STEP 1: Input Action (Franka Robot)")
print("─" * 80)
action = np.array([0.5, -0.3, 0.8, -0.1, 0.2, 0.6, -0.4, 0.05, -0.02])
print(f"  9D action vector (joint velocities/positions):")
print(f"  {action}")
print(f"  Joint 0 (base): {action[0]:+.2f}")
print(f"  Joint 1 (shoulder): {action[1]:+.2f}")
print(f"  Joint 2 (elbow): {action[2]:+.2f}")
print(f"  ...")
print(f"  Joint 8 (gripper): {action[8]:+.2f}")

# Step 2: Encoder
print("\n" + "─" * 80)
print("STEP 2: Encoder (MLP)")
print("─" * 80)
print("  Architecture: Linear(9→128) → ReLU → Linear(128→128) → ReLU → Linear(128→512)")
print("  Input shape: (9,)")
# Simulate encoder output (in practice, this is learned)
latent = np.random.randn(512) * 0.5
print(f"  Output shape: (512,)")
print(f"  First 10 values: {latent[:10]}")
print(f"  This is a CONTINUOUS representation in 512D space")

# Step 3: Residual Vector Quantization Layer 1
print("\n" + "─" * 80)
print("STEP 3: First Quantizer (Coarse Pattern)")
print("─" * 80)
print("  Codebook 1: 16 vectors of dimension 512")
print("  Process: Find the nearest of these 16 vectors")
print()

# Simulate codebook (in practice, these are learned)
codebook_1 = np.random.randn(16, 512) * 0.5

# Calculate distances (Euclidean)
print("  Calculating distances to all 16 codebook vectors:")
distances_1 = np.linalg.norm(codebook_1 - latent, axis=1)
for i, d in enumerate(distances_1):
    marker = " ← NEAREST" if i == np.argmin(distances_1) else ""
    print(f"    Code {i:2d}: distance = {d:.3f}{marker}")

code_1 = np.argmin(distances_1)
quantized_1 = codebook_1[code_1]
print()
print(f"  ✓ Selected code: {code_1}")
print(f"  ✓ Quantized vector shape: (512,)")
print(f"  ✓ First 10 values: {quantized_1[:10]}")

# Step 4: Residual calculation
print("\n" + "─" * 80)
print("STEP 4: Calculate Residual")
print("─" * 80)
residual = latent - quantized_1
print(f"  Residual = Original latent - Quantized vector")
print(f"  Residual shape: (512,)")
print(f"  First 10 values: {residual[:10]}")
print(f"  Mean absolute residual: {np.abs(residual).mean():.3f}")
print(f"  This captures the 'error' that the first code didn't represent")

# Step 5: Residual Vector Quantization Layer 2
print("\n" + "─" * 80)
print("STEP 5: Second Quantizer (Fine-grained Correction)")
print("─" * 80)
print("  Codebook 2: 16 vectors of dimension 512")
print("  Process: Quantize the RESIDUAL")
print()

codebook_2 = np.random.randn(16, 512) * 0.5
distances_2 = np.linalg.norm(codebook_2 - residual, axis=1)

print("  Calculating distances to all 16 codebook vectors:")
for i, d in enumerate(distances_2):
    marker = " ← NEAREST" if i == np.argmin(distances_2) else ""
    print(f"    Code {i:2d}: distance = {d:.3f}{marker}")

code_2 = np.argmin(distances_2)
quantized_2 = codebook_2[code_2]
print()
print(f"  ✓ Selected code: {code_2}")
print(f"  ✓ Quantized vector shape: (512,)")
print(f"  ✓ First 10 values: {quantized_2[:10]}")

# Step 6: Final quantized representation
print("\n" + "─" * 80)
print("STEP 6: Combine Quantized Vectors")
print("─" * 80)
final_quantized = quantized_1 + quantized_2
final_codes = [code_1, code_2]

print(f"  Final quantized = quantized_1 + quantized_2")
print(f"  Final quantized shape: (512,)")
print(f"  First 10 values: {final_quantized[:10]}")
print()
print(f"  📌 DISCRETE CODES: {final_codes}")
print(f"     Code 1 (coarse): {code_1}")
print(f"     Code 2 (refine): {code_2}")
print()
print(f"  This action is now represented by just 2 integers!")
print(f"  These codes can be used by a GPT model for prediction.")

# Step 7: Decoder
print("\n" + "─" * 80)
print("STEP 7: Decoder (MLP)")
print("─" * 80)
print("  Architecture: Linear(512→128) → ReLU → Linear(128→128) → ReLU → Linear(128→9)")
print(f"  Input: final_quantized, shape (512,)")

# Simulate decoder output
reconstructed = action + np.random.randn(9) * 0.1  # Close to original
print(f"  Output: reconstructed action, shape (9,)")
print(f"  {reconstructed}")

# Step 8: Comparison
print("\n" + "─" * 80)
print("STEP 8: Reconstruction Quality")
print("─" * 80)
print("  Original vs Reconstructed:")
print()
print("  Joint  |  Original  |  Reconstructed  |  Error")
print("  " + "─" * 50)
for i in range(9):
    error = reconstructed[i] - action[i]
    print(f"    {i}    |   {action[i]:+.3f}    |    {reconstructed[i]:+.3f}      |  {error:+.3f}")
print()
mse = np.mean((action - reconstructed) ** 2)
mae = np.mean(np.abs(action - reconstructed))
print(f"  Mean Squared Error: {mse:.4f}")
print(f"  Mean Absolute Error: {mae:.4f}")

# Summary
print("\n" + "=" * 80)
print("SUMMARY: What Just Happened?")
print("=" * 80)
print(f"""
1. Started with continuous 9D action
2. Encoder compressed it to continuous 512D latent
3. Quantizer layer 1 picked code {code_1} (one of 16 options)
4. Quantizer layer 2 picked code {code_2} (one of 16 options)
5. Final representation: [{code_1}, {code_2}] ← Just 2 integers!
6. Decoder reconstructed action from quantized latent
7. Reconstruction is close to original ✓

KEY INSIGHT:
  The action is now represented by discrete codes [{code_1}, {code_2}]
  A GPT model can learn to predict these codes from observations
  At inference: GPT generates codes → VQ-VAE decodes → Robot actions!

VOCABULARY ANALOGY:
  If we think of actions as sentences:
  - Code {code_1} (layer 1) = choosing a word family (e.g., "verbs")
  - Code {code_2} (layer 2) = choosing specific word (e.g., "reaching")
  - Together [{code_1}, {code_2}] = a specific action primitive
  - The robot has a vocabulary of 256 (16×16) action "words"
""")

print("=" * 80)
print("✅ CONCRETE EXAMPLE COMPLETE")
print("=" * 80)


