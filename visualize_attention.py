import torch
import numpy as np
import matplotlib.pyplot as plt
from optical_renderer import OpticalRenderer
from visual_encoder import VisualEncoder
from infinite_attention import InfiniteAttention
from PIL import Image

def visualize_attention():
    print("=== Generating Attention Heatmap ===")
    
    # 1. Setup Pipeline (Same as experiment)
    base_text = "The quick brown fox jumps over the lazy dog. "
    long_context_text = base_text * 400
    
    renderer = OpticalRenderer(image_width=1024, font_size=10)
    context_image = renderer.render_text_to_image(long_context_text)
    img_tensor = renderer.image_to_tensor(context_image).unsqueeze(0)
    
    patch_size = 32
    encoder = VisualEncoder(patch_size=patch_size, dim=256)
    
    # 2. Get Compressed Context
    # We need to hook or manually run parts to map patches back to pixels
    compressed_context = encoder(img_tensor)
    
    # 3. Run Attention
    # We'll create a "fake" query that attends strongly to specific random patches
    # just to demonstrate the visualization capability.
    # In a real trained model, this would naturally attend to relevant text.
    query = torch.randn(1, 1, 256)
    attn_layer = InfiniteAttention(dim=256)
    _, attn_weights = attn_layer(query, compressed_context)
    
    # attn_weights is (Batch, Heads, Q_Len, K_Len) -> (1, 4, 1, 1760)
    # Average over heads for visualization
    avg_attn = attn_weights.mean(dim=1).squeeze(0).squeeze(0) # (1760,)
    
    # 4. Reshape Attention to Image Grid
    # We need to know the grid dimensions (H_patches, W_patches)
    # Recall encoder padding logic:
    _, _, h_img, w_img = img_tensor.shape
    p = patch_size
    
    # Calculate padded dimensions used in encoder
    h_pad = (p - (h_img % p)) % p
    w_pad = (p - (w_img % p)) % p
    padded_h = h_img + h_pad
    padded_w = w_img + w_pad
    
    n_rows = padded_h // p
    n_cols = padded_w // p
    
    print(f"Grid Shape: {n_rows}x{n_cols} = {n_rows*n_cols} patches")
    print(f"Attention Tokens: {len(avg_attn)}")
    
    # Reshape (N_patches) -> (Rows, Cols)
    # Ensure sizes match (truncate if extra pos embeddings or padding issues occurred)
    num_patches = n_rows * n_cols
    attn_grid = avg_attn[:num_patches].view(n_rows, n_cols).detach().numpy()
    
    # 5. Upscale Heatmap to match Image Size
    # We resize the small grid (e.g., 54x32) back up to (1736x1024)
    heatmap_img = Image.fromarray((attn_grid * 255 / attn_grid.max()).astype(np.uint8), mode='L')
    heatmap_img = heatmap_img.resize(context_image.size, resample=Image.NEAREST)
    
    # 6. Overlay
    # Create a color map
    plt.figure(figsize=(10, 20))
    plt.imshow(context_image)
    plt.imshow(heatmap_img, cmap='jet', alpha=0.5) # Overlay with transparency
    plt.axis('off')
    plt.title("DeepSeek-OCR Attention Visualization (Simulated)")
    plt.tight_layout()
    plt.savefig("attention_heatmap.png", dpi=150)
    print("Saved visualization to 'attention_heatmap.png'")

if __name__ == "__main__":
    visualize_attention()
