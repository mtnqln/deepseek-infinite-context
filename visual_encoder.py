import torch
import torch.nn as nn
from einops import rearrange, repeat
from optical_renderer import OpticalRenderer

class VisualEncoder(nn.Module):
    """
    A simplified Vision Transformer (ViT) encoder.
    Takes an image, patches it, and projects it into a latent space.
    """
    def __init__(self, patch_size=16, dim=256, depth=2, heads=4, mlp_dim=512, channels=3):
        super().__init__()
        self.patch_size = patch_size
        self.dim = dim
        
        # Patch Embedding
        patch_dim = channels * patch_size * patch_size
        self.to_patch_embedding = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        # Position Embedding (Simple sinusoidal or learned)
        # For "Infinite Context", we use rotary or relative usually, 
        # but here we'll use a large learned buffer for simplicity.
        self.pos_embedding = nn.Parameter(torch.randn(1, 20000, dim)) # Support up to 20k patches
        
        # Transformer Blocks
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, batch_first=True),
            num_layers=depth
        )
        
        self.norm = nn.LayerNorm(dim)

    def forward(self, img_tensor):
        """
        Args:
            img_tensor: (Batch, Channels, Height, Width)
        Returns:
            latents: (Batch, Num_Patches, Dim)
        """
        p = self.patch_size
        
        # 1. Patchify: Break image into p x p chunks
        # (B, C, H, W) -> (B, N, P*P*C)
        # Note: We need to handle images that aren't perfectly divisible by patch size
        _, _, h, w = img_tensor.shape
        
        # Pad height/width if needed
        h_pad = (p - (h % p)) % p
        w_pad = (p - (w % p)) % p
        if h_pad > 0 or w_pad > 0:
            img_tensor = torch.nn.functional.pad(img_tensor, (0, w_pad, 0, h_pad), value=1.0) # Pad with white
            
        patches = rearrange(img_tensor, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=p, p2=p)
        
        # 2. Linear Projection
        x = self.to_patch_embedding(patches)
        
        # 3. Add Positional Embeddings (Broadcast/Truncate to match seq len)
        seq_len = x.shape[1]
        x += self.pos_embedding[:, :seq_len, :]
        
        # 4. Transformer Encoder
        x = self.transformer(x)
        x = self.norm(x)
        
        return x

if __name__ == "__main__":
    # Quick Test
    encoder = VisualEncoder()
    dummy_img = torch.randn(1, 3, 1024, 800) # A tall image
    latents = encoder(dummy_img)
    print(f"Input Image Shape: {dummy_img.shape}")
    print(f"Output Latents Shape: {latents.shape}")
