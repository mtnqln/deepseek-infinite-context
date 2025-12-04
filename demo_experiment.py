import torch
import textwrap
from optical_renderer import OpticalRenderer
from visual_encoder import VisualEncoder
from infinite_attention import InfiniteAttention

def run_experiment():
    print("=== DeepSeek-OCR: Context Optical Compression Experiment ===")
    
    # 1. Generate "Infinite" Context
    # We'll use a repetitive but structured text to simulate a long document.
    base_text = "The quick brown fox jumps over the lazy dog. "
    long_context_text = base_text * 400  # ~18000 characters
    print(f"\n[1] Original Context Length: {len(long_context_text)} characters")
    
    # 2. Optical Compression (Text -> Image)
    # Denser text packing: wider image, smaller font
    renderer = OpticalRenderer(image_width=1024, font_size=10)
    context_image = renderer.render_text_to_image(long_context_text)
    
    # Save debug image
    context_image.save("debug_context_visual.png")
    
    # Convert to tensor (Batch=1)
    img_tensor = renderer.image_to_tensor(context_image).unsqueeze(0)
    print(f"[2] Rendered Image Shape: {img_tensor.shape} (Batch, Channels, Height, Width)")
    
    # Calculate Theoretical Compression
    # Text Tokens (approx 4 chars/token)
    est_text_tokens = len(long_context_text) / 4
    
    # Visual Tokens (32x32 patches for higher compression)
    patch_size = 32
    h, w = img_tensor.shape[2], img_tensor.shape[3]
    num_patches = (h // patch_size) * (w // patch_size) # Approximation excluding padding
    
    print(f"\n--- Compression Analysis ---")
    print(f"Estimated Text Tokens (Llama-style): ~{int(est_text_tokens)}")
    print(f"Visual Tokens (Patch-{patch_size}): {num_patches}")
    print(f"Compression Ratio: {est_text_tokens / num_patches:.2f}x")
    print(f"(Note: 1 visual token represents ~{est_text_tokens / num_patches:.1f} text tokens)")

    # 3. Visual Encoding
    encoder = VisualEncoder(patch_size=patch_size, dim=256)
    compressed_context = encoder(img_tensor)
    print(f"\n[3] Encoded Context Shape: {compressed_context.shape} (Batch, Seq_Len, Dim)")
    
    # 4. Infinite Attention Query
    # Simulate a "Question" vector (e.g., "What does the fox do?")
    # In a real system, this would be a text embedding. Here we use a random vector.
    query_vector = torch.randn(1, 1, 256) # 1 query token
    
    attn_layer = InfiniteAttention(dim=256)
    context_response, attn_weights = attn_layer(query_vector, compressed_context)
    
    print(f"\n[4] Attention Mechanism")
    print(f"Query performed against {compressed_context.shape[1]} visual tokens.")
    print(f"Response Vector Shape: {context_response.shape}")
    print(f"Max Attention Weight: {attn_weights.max().item():.4f} (Softmax peak)")
    
    print("\n=== Experiment Complete ===")
    print("Visual representation saved to 'debug_context_visual.png'")

if __name__ == "__main__":
    run_experiment()
