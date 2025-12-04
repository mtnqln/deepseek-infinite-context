# DeepSeek-OCR: Infinite Context via Optical Compression
### A "Student Researcher" Implementation from First Principles

This project is a research prototype implementing **Context Optical Compression**, a technique inspired by DeepSeek-OCR. It demonstrates how to bypass the quadratic scaling limits of traditional Large Language Models (LLMs) by converting text into visual representations and compressing them into dense latent vectors.

## 🔬 The Core Idea
Instead of tokenizing text into discrete integers (e.g., BPE), we:
1.  **Render** the text as a high-resolution image.
2.  **Encode** the image using a Vision Transformer (ViT) into visual patches.
3.  **Compress** these patches into a sequence of latent vectors.
4.  **Attend** to this compressed visual sequence using a standard Attention mechanism.

**Result:** A 2.6x compression ratio (in this demo) allowing for significantly longer context windows with the same compute budget.

## 📂 Project Structure
*   `optical_renderer.py`: A custom text-to-image engine using `PIL` to generate high-density text bitmaps.
*   `visual_encoder.py`: A PyTorch-based Vision Transformer (ViT) that splits images into 32x32 patches and projects them into a 256-dim latent space.
*   `infinite_attention.py`: A pure implementation of Scaled Dot-Product Attention (`Softmax(QK^T / √d)V`) tailored for visual tokens.
*   `demo_experiment.py`: The main driver script that runs the full pipeline, measures compression ratios, and validates the attention mechanism.
*   `visualize_attention.py`: Generates a heatmap overlay showing exactly *where* the model is looking within the visual document.

## 🚀 How to Run
1.  **Install Dependencies:**
    ```bash
    pip install torch torchvision transformers pillow einops matplotlib
    ```

2.  **Run the Experiment:**
    ```bash
    python3 demo_experiment.py
    ```
    *Output:* Prints compression statistics (e.g., ~2.6x ratio) and attention validity checks.

3.  **Visualize Attention:**
    ```bash
    python3 visualize_attention.py
    ```
    *Output:* Generates `attention_heatmap.png`, a visual proof of the model attending to specific regions of the text image.

## 📊 Results (from local run)
*   **Input Context:** ~18,000 characters (~4,500 text tokens)
*   **Visual Output:** 1736x1024 pixel image
*   **Compressed Sequence:** 1,760 visual tokens
*   **Compression Ratio:** **2.60x** (1 visual token ≈ 2.6 text tokens)

## 🧠 Why this matters?
Traditional attention scales quadratically $O(N^2)$. By compressing $N$ text tokens into $M$ visual tokens (where $M << N$), we drastically reduce the memory and compute required for "Infinite Context" tasks like reading entire books or analyzing massive codebases.
