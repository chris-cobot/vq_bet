"""
Show the exact code lines where gradients flow in ResidualVQ
"""

print("=" * 80)
print("GRADIENT FLOW: CODE LINES ANNOTATED")
print("=" * 80)

print("\n📍 Line-by-line trace through residual_vq.py forward() method:\n")

code_with_gradients = """
132: num_quant, quant_dropout_multiple_of, return_loss, device = self.num_quantizers, ...
133:
134: x = self.project_in(x)  
     ↑ GRADIENT CHECKPOINT 1: x enters, requires_grad=True
     
138: quantized_out = 0.
     ↑ GRADIENT CHECKPOINT 2: Will accumulate gradients from all layers
     
139: residual = x
     ↑ GRADIENT CHECKPOINT 3: residual now connected to x's computation graph
     
165: for quantizer_index, layer in enumerate(self.layers):
     
     ─────────── ITERATION 0 (First Quantizer) ───────────
     
     176: quantized, *rest = layer(residual, ...)
          ↑ Goes into VectorQuantize.forward()
          ↑ Inside (line 925 of vector_quantize_pytorch.py):
          ↑     quantize = x + (quantize - x).detach()  ← STE!
          ↑ GRADIENT: ∂quantized/∂residual = 1 (flows through!)
          
     178: residual = residual - quantized.detach()
          ↑                      └────────┬────────┘
          ↑                              NO GRADIENT FLOW
          ↑ Why? .detach() stops gradient from quantized back to residual
          ↑ This prevents "double counting" in next layer
          ↑ New residual still connected to original residual through first term
          
     179: quantized_out = quantized_out + quantized
          ↑                                ↑
          ↑                                GRADIENT FLOWS
          ↑ quantized_out now has gradient path to residual (layer 0)
          
     ─────────── ITERATION 1 (Second Quantizer) ───────────
     
     176: quantized, *rest = layer(residual, ...)  ← residual from layer 0
          ↑ Another STE inside VectorQuantize
          ↑ GRADIENT: ∂quantized/∂residual = 1 (flows through!)
          
     178: residual = residual - quantized.detach()
          ↑ (not used again since this is the last layer)
          
     179: quantized_out = quantized_out + quantized
          ↑ quantized_out now has gradient paths from BOTH layers
          
193: quantized_out = self.project_out(quantized_out)
     ↑ GRADIENT: Flows through project_out (usually Linear or Identity)
     
204: return quantized_out
     ↑ GRADIENT CHECKPOINT 4: Output connected to loss
"""

print(code_with_gradients)

print("\n" + "=" * 80)
print("GRADIENT FLOW SUMMARY")
print("=" * 80)

print("""
Backward pass (loss.backward() is called):

Loss
  ↓ [grad flows]
∂Loss/∂quantized_out (line 193)
  ↓ [grad flows through project_out]
∂Loss/∂quantized_out (line 179, after both layers)
  ↓ [splits into two paths from the += operations]
  │
  ├─→ ∂Loss/∂quantized₁ (from line 179, iteration 1)
  │     ↓ [grad flows through STE in VectorQuantize]
  │   ∂Loss/∂residual₁ (line 176, iteration 1)
  │     ↓ [grad flows through: residual₁ = residual₀ - quantized₀.detach()]
  │     ↓ [.detach() blocks gradient from quantized₀, but residual₀ flows]
  │   ∂Loss/∂residual₀ (line 178, iteration 0)
  │     ↓ [residual₀ = x initially]
  │   ∂Loss/∂x (line 134)
  │     ↓ [grad flows through project_in]
  │   ∂Loss/∂x_input ✅
  │
  └─→ ∂Loss/∂quantized₀ (from line 179, iteration 0)
        ↓ [grad flows through STE in VectorQuantize]
      ∂Loss/∂residual₀ (line 176, iteration 0)
        ↓ [residual₀ = x initially]
      ∂Loss/∂x (line 134)
        ↓ [grad flows through project_in]
      ∂Loss/∂x_input ✅

Both paths converge! Gradients successfully reach the input x.
""")

print("\n" + "=" * 80)
print("THE TWO CRITICAL .detach() OPERATIONS")
print("=" * 80)

print("""
1️⃣  Straight-Through Estimator (in VectorQuantize, line 925):
    
    quantize = x + (quantize - x).detach()
               ↑   └──────┬──────┘
               |          |
               |       Detached (constant in backward)
               |
            Not detached (gradient flows)
    
    Forward:  x + (q - x) = q ✓
    Backward: ∂/∂x = 1 + 0 = 1 ✓
    
    Effect: Gradients flow as if quantization was identity function


2️⃣  Residual Update (in ResidualVQ, line 178):
    
    residual = residual - quantized.detach()
               ↑          └────┬────┘
               |               |
               |          Detached (no gradient)
               |
            Not detached (gradient flows from previous)
    
    Backward: ∂residual_new/∂residual_old = 1
              ∂residual_new/∂quantized = 0 (blocked!)
    
    Effect: Each layer's gradient is independent, no interference


Together, these enable training through discrete quantization! 🎉
""")

print("=" * 80)


