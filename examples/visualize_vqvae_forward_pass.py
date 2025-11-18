"""
Visualize what happens during a single VQ-VAE forward pass with actual dimensions.
"""
import torch
import numpy as np

print("=" * 80)
print("VQ-VAE FORWARD PASS VISUALIZATION")
print("=" * 80)

# Simulate configuration from pretrain_kitchen.yaml
batch_size = 2048  # from config
action_dim = 9     # Franka robot DOF
action_window = 1  # Single timestep
latent_dim = 512   # n_latent_dims
num_quantizers = 2 # vqvae_groups
codebook_size = 16 # vqvae_n_embed per quantizer

print(f"\n📊 Batch Configuration:")
print(f"  Batch size: {batch_size}")
print(f"  Action dimension: {action_dim}")
print(f"  Action window: {action_window}")
print(f"  Latent dimension: {latent_dim}")

# Simulate a batch of actions
actions = torch.randn(batch_size, action_window, action_dim)
print(f"\n1️⃣  INPUT: Action batch")
print(f"  Shape: {actions.shape}")
print(f"  Meaning: {batch_size} actions, each is a {action_dim}D vector")
print(f"  Example action[0]: {actions[0].squeeze().numpy()[:3]}... (showing first 3 dims)")

# ENCODER
print(f"\n2️⃣  ENCODER: MLP(9 → 128 → 128 → 512)")
# Flatten if needed
actions_flat = actions.reshape(batch_size, -1)  # (2048, 9)
print(f"  After preprocessing: {actions_flat.shape}")

# Simulate encoder output
latent_continuous = torch.randn(batch_size, latent_dim)
print(f"  After encoding: {latent_continuous.shape}")
print(f"  Meaning: {batch_size} continuous latent vectors of dimension {latent_dim}")
print(f"  Example latent[0, :5]: {latent_continuous[0, :5].numpy()}")

# RESIDUAL VECTOR QUANTIZATION
print(f"\n3️⃣  RESIDUAL VECTOR QUANTIZATION (2 layers)")
print(f"  ─────────────────────────────────────────────────")

# Layer 1
print(f"\n  Layer 1: First Quantizer")
print(f"    • Input: latent_continuous with shape {latent_continuous.shape}")
print(f"    • Codebook 1: {codebook_size} vectors of dimension {latent_dim}")
print(f"    • Process: Find nearest codebook vector for each sample")

# Simulate quantization
codes_layer1 = torch.randint(0, codebook_size, (batch_size, 1))
quantized_layer1 = torch.randn(batch_size, latent_dim)
residual = latent_continuous - quantized_layer1

print(f"    • Output codes: shape {codes_layer1.shape}")
print(f"      Example: {codes_layer1[:5].squeeze().tolist()}")
print(f"    • Quantized vectors: shape {quantized_layer1.shape}")
print(f"    • Residual: shape {residual.shape}")

# Layer 2
print(f"\n  Layer 2: Second Quantizer (on residual)")
print(f"    • Input: residual with shape {residual.shape}")
print(f"    • Codebook 2: {codebook_size} vectors of dimension {latent_dim}")
print(f"    • Process: Quantize the residual from layer 1")

codes_layer2 = torch.randint(0, codebook_size, (batch_size, 1))
quantized_layer2 = torch.randn(batch_size, latent_dim)

print(f"    • Output codes: shape {codes_layer2.shape}")
print(f"      Example: {codes_layer2[:5].squeeze().tolist()}")
print(f"    • Quantized vectors: shape {quantized_layer2.shape}")

# Combine
final_codes = torch.cat([codes_layer1, codes_layer2], dim=-1)
final_quantized = quantized_layer1 + quantized_layer2

print(f"\n  Combined Result:")
print(f"    • Final codes: shape {final_codes.shape}")
print(f"      Example pairs: {final_codes[:5].tolist()}")
print(f"    • Final quantized latent: {final_quantized.shape}")
print(f"      (= sum of both quantized vectors)")

# DECODER
print(f"\n4️⃣  DECODER: MLP(512 → 128 → 128 → 9)")
reconstructed = torch.randn(batch_size, action_dim)
print(f"  Output: reconstructed actions with shape {reconstructed.shape}")
print(f"  Example reconstructed[0]: {reconstructed[0].numpy()[:3]}...")

# METRICS
print(f"\n5️⃣  METRICS LOGGED TO WANDB:")
unique_codes = torch.unique(final_codes.flatten())
unique_combinations = torch.unique(final_codes, dim=0)

n_different_codes = len(unique_codes)
n_different_combinations = len(unique_combinations)

print(f"  • pretrain/n_different_codes: {n_different_codes}")
print(f"    → Out of {codebook_size * num_quantizers} possible indices, {n_different_codes} are used")
print(f"  • pretrain/n_different_combinations: {n_different_combinations}")
print(f"    → Out of {codebook_size ** num_quantizers} possible pairs, {n_different_combinations} unique")

# LOSSES
print(f"\n6️⃣  LOSSES:")
encoder_loss = torch.nn.functional.l1_loss(actions_flat, reconstructed)
vq_loss = torch.randn(1).abs()  # Simulated
recon_loss = torch.nn.functional.mse_loss(actions_flat, reconstructed)

print(f"  • Encoder loss (L1): {encoder_loss.item():.4f}")
print(f"    → How well decoder reconstructs from quantized latent")
print(f"  • VQ loss: {vq_loss.item():.4f}")
print(f"    → Pulls encoder outputs toward codebook vectors")
print(f"  • Reconstruction loss (MSE): {recon_loss.item():.4f}")
print(f"    → Overall reconstruction quality metric")

# CODE INTERPRETATION
print(f"\n" + "=" * 80)
print("💡 INTERPRETING THE CODES")
print("=" * 80)

print(f"\nExample: Action sample gets encoded to codes [7, 12]")
print(f"  Meaning:")
print(f"    • Codebook 1, vector 7: Coarse action pattern")
print(f"    • Codebook 2, vector 12: Fine-grained adjustment")
print(f"    • Combined: Specific action primitive in the learned vocabulary")

print(f"\nAnother example: Action sample gets codes [7, 3]")
print(f"  • Same coarse pattern (7) but different refinement (3)")
print(f"  • Results in a different but related action")

print(f"\nYet another: Action sample gets codes [15, 12]")
print(f"  • Different coarse pattern (15) with refinement (12)")
print(f"  • Likely a very different action type")

print(f"\n" + "=" * 80)
print("🔄 DATA FLOW SUMMARY")
print("=" * 80)
print(f"""
Batch of {batch_size} actions (shape: {batch_size} × {action_dim})
    ↓
ENCODER (MLP)
    ↓
Continuous latent (shape: {batch_size} × {latent_dim})
    ↓
QUANTIZER LAYER 1 (Codebook size: {codebook_size})
    ↓
Code₁ (shape: {batch_size} × 1) + Residual₁
    ↓
QUANTIZER LAYER 2 (Codebook size: {codebook_size})
    ↓
Code₂ (shape: {batch_size} × 1)
    ↓
Final codes (shape: {batch_size} × 2)  ← DISCRETE REPRESENTATION
Final quantized (shape: {batch_size} × {latent_dim})
    ↓
DECODER (MLP)
    ↓
Reconstructed actions (shape: {batch_size} × {action_dim})
""")

print(f"\n" + "=" * 80)
print("✅ FORWARD PASS COMPLETE")
print("=" * 80)


