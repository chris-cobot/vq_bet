# VQ-VAE Architecture Summary for Franka Kitchen Pretraining

## Quick Reference

### Configuration (from `pretrain_kitchen.yaml`)
```yaml
vqvae_model:
  input_dim_h: 1           # action_window_size (temporal dimension)
  input_dim_w: 9           # action dimension (9 DOF Franka robot)
  n_latent_dims: 512       # latent embedding dimension
  vqvae_n_embed: 16        # codebook size per quantizer
  vqvae_groups: 2          # number of residual quantizers
```

## Architecture Overview

```
Actions (9D) → Encoder (MLP) → Latent (512D) → RVQ (2 layers) → Codes [2 indices]
                                                      ↓
Reconstructed ← Decoder (MLP) ← Quantized Latent ← Codebook Lookup
```

## Components in Detail

### 1. Encoder
- **Type**: MLP (Multi-Layer Perceptron)
- **Architecture**: `Linear(9→128) → ReLU → Linear(128→128) → ReLU → Linear(128→512)`
- **Input**: 9D action vector (Franka robot joint commands)
- **Output**: 512D continuous latent representation

### 2. Residual Vector Quantizer (RVQ)
- **Number of layers**: 2 (hierarchical)
- **Codebook size per layer**: 16 vectors
- **Vector dimension**: 512D

**How it works:**
1. **Layer 1**: Find nearest of 16 codebook vectors → get code₁ (0-15)
2. Compute residual = latent - quantized₁
3. **Layer 2**: Quantize residual → get code₂ (0-15)
4. **Final output**: codes = [code₁, code₂], quantized = quantized₁ + quantized₂

**Total code space**: 16 × 16 = 256 possible combinations

### 3. Decoder
- **Type**: MLP
- **Architecture**: `Linear(512→128) → ReLU → Linear(128→128) → ReLU → Linear(128→9)`
- **Input**: 512D quantized latent
- **Output**: 9D reconstructed action

## Understanding the Codes

### What are codes?
- **Discrete indices** (integers 0-15) representing learned action patterns
- Each action gets encoded to 2 codes: `[code₁, code₂]`
- Think of them as "words" in a vocabulary of robot actions

### Example
```
Action: [0.5, -0.2, 0.8, ..., 0.3] → Encoder → Codes: [7, 12]
                                              ↓
Codebook lookup: vector₇⁽¹⁾ + vector₁₂⁽²⁾ → Decoder → Reconstructed action
```

### Code Interpretation
- `[7, 12]`: Code 7 captures coarse action pattern, code 12 refines it
- `[7, 3]`: Same coarse pattern (7), different refinement (3) → related action
- `[15, 12]`: Different coarse pattern → likely very different action

## Metrics Explained

### `pretrain/n_different_codes`
- **Range**: 0 to 32 (16 codes × 2 layers)
- **Meaning**: Number of unique indices used in a batch
- **Good**: 25-32 (most codes are active, no dead codes)
- **Poor**: < 10 (many unused codes, poor codebook utilization)

### `pretrain/n_different_combinations`
- **Range**: 0 to 256 (16² possible pairs)
- **Meaning**: Number of unique code pairs `[code₁, code₂]` in a batch
- **Good**: 100-256 (rich vocabulary of action primitives)
- **Poor**: < 20 (limited diversity, model may be collapsing)

### Example Interpretation
```
Batch with 2048 samples:
  n_different_codes = 28       → 28/32 indices used ✓
  n_different_combinations = 156 → 156/256 unique pairs ✓
  
Interpretation: Excellent codebook utilization and action diversity!
```

## Why Residual VQ?

### Single Quantizer (naive approach)
- Only 16 possible codes
- Limited expressiveness
- Each code must represent very different actions

### Residual VQ (used in VQ-BET)
- **256 possible combinations** (16 × 16)
- **Hierarchical**: Layer 1 = coarse, Layer 2 = fine details
- **Better reconstruction quality**
- Used in state-of-the-art models (SoundStream, EnCodec, MusicLM)

## Training Process

### Forward Pass
1. Batch of actions (N × 9) → Encoder → Latent (N × 512)
2. Quantize with RVQ → Codes (N × 2), Quantized latent (N × 512)
3. Decode → Reconstructed actions (N × 9)

### Losses
```python
encoder_loss = ||original_actions - reconstructed_actions||₁
vq_loss = commitment_loss  # pulls encoder toward codebook
total_loss = encoder_loss + 5 × vq_loss
```

### Optimization
- **Optimizer**: Adam (lr=1e-3, weight_decay=1e-4)
- **Batch size**: 2048
- **Epochs**: 301
- **Saves**: Every 50 epochs

## Usage in VQ-BET Pipeline

### Phase 1: VQ-VAE Pretraining (this step)
- Learn discrete action vocabulary
- Output: Trained VQ-VAE with learned codebooks

### Phase 2: Behavior Transformer Training
- Use frozen VQ-VAE encoder to convert actions → codes
- Train GPT to predict code sequences from observations
- GPT learns: `observation → next code → next code → ...`

### Phase 3: Inference
- GPT generates code sequences from observations
- VQ-VAE decoder converts codes → actions
- Robot executes actions

## Dataset Preprocessing

**Minimal preprocessing:**
- ✓ Load from `.npy` files
- ✓ Transpose from (T, N, D) to (N, T, D)
- ✓ Convert to PyTorch tensors
- ✗ No normalization
- ✗ No augmentation

**Relay Kitchen Dataset:**
- 566 trajectories
- ~227 timesteps per trajectory
- 9D actions (continuous, range ≈ [-1, 1])
- 60D observations (robot + object states)

## Key Files

- **Config**: `examples/configs/pretrain_kitchen.yaml`
- **Training script**: `examples/pretrain_vqvae.py`
- **VQ-VAE model**: `vqvae/vqvae.py`
- **RVQ implementation**: `vector_quantize_pytorch/residual_vq.py`
- **Dataset**: `examples/dataset.py` (`RelayKitchenTrajectoryDataset`)

## References

- **Paper**: "Behavior Transformers: Cloning k modes with one stone" (VQ-BET)
- **RVQ Paper**: "SoundStream: An End-to-End Neural Audio Codec" (Google)
- **Related**: VQ-VAE, VQ-VAE-2, EnCodec, MusicLM


