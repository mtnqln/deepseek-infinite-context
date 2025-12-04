import torch
from PIL import Image, ImageDraw, ImageFont
import textwrap
import math

class OpticalRenderer:
    def __init__(self, font_path="/usr/share/fonts/TTF/MesloLGS-NF-Bold-Italic.ttf", font_size=16, image_width=800):
        self.font_path = font_path
        self.font_size = font_size
        self.image_width = image_width
        try:
            self.font = ImageFont.truetype(font_path, font_size)
        except IOError:
            print(f"Warning: Font not found at {font_path}. Using default.")
            self.font = ImageFont.load_default()
            
        # Calculate char dimensions approximation
        left, top, right, bottom = self.font.getbbox("A")
        self.char_w = right - left
        self.char_h = bottom - top
        
        # Characters per line
        self.chars_per_line = image_width // (self.char_w + 1)

    def render_text_to_image(self, text: str) -> Image.Image:
        """
        Renders a long string of text into a single vertical image.
        """
        lines = textwrap.wrap(text, width=self.chars_per_line)
        
        # Calculate required height
        line_height = self.char_h + 4 # Padding
        image_height = len(lines) * line_height + 20 # Padding bottom
        
        img = Image.new('RGB', (self.image_width, image_height), color='white')
        draw = ImageDraw.Draw(img)
        
        y_text = 10
        for line in lines:
            draw.text((10, y_text), line, font=self.font, fill='black')
            y_text += line_height
            
        return img

    def image_to_tensor(self, img: Image.Image):
        """
        Converts PIL Image to Torch Tensor (C, H, W) normalized [0, 1]
        """
        import torchvision.transforms.functional as F
        return F.to_tensor(img)

if __name__ == "__main__":
    renderer = OpticalRenderer()
    img = renderer.render_text_to_image("Hello " * 500)
    img.save("test_render.png")
    print(f"Rendered image size: {img.size}")
