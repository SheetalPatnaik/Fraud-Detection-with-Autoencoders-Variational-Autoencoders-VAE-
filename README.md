# 💳 Fraud Detection with Autoencoders + 🧥 Variational Autoencoder (VAE) on Fashion-MNIST

This project explores **unsupervised and semi-supervised anomaly detection** using **Autoencoders** for financial fraud, combined with a **Variational Autoencoder (VAE)** for representation learning on Fashion-MNIST.  
It was developed as part of my **Deep Learning coursework (DATA 255 @ SJSU)** and showcases how different autoencoder architectures and latent representations can uncover anomalies in high-dimensional data.

---

## 🔑 Project Highlights
- **Fraud Detection (Credit Card Dataset)**  
  - Implemented **Vanilla Autoencoder**, **Deep Autoencoder**, **Sparse Autoencoder**, and **Denoising Autoencoder**.  
  - Used **reconstruction error thresholds (95th percentile of non-fraud errors)** to flag anomalies.  
  - Compared performance using **Precision, Recall, F1, ROC-AUC, PR-AUC**.  
  - **Result:** Sparse Autoencoder delivered the best balance across metrics.  

- **Representation Learning (Fashion-MNIST)**  
  - Built a **Variational Autoencoder (VAE)** with convolutional encoder/decoder.  
  - Used **latent space (2D)** to visualize clustering of clothing categories.  
  - Achieved meaningful **class separation in latent space**, enabling semantic interpolation and controlled generation.  

---

## 📊 Key Results

### 🔹 Fraud Detection with Autoencoders
| Model              | Precision | Recall | F1-score | PR-AUC | Notes |
|--------------------|-----------|--------|----------|--------|-------|
| Vanilla AE         | Moderate  | Moderate | Lower PR-AUC | Decent baseline |
| Deep AE            | Better reconstruction, but unstable | Similar recall to Vanilla AE |
| **Sparse AE**      | **Best Precision/Recall balance** | Strong PR-AUC | Best performer |
| Denoising AE       | Weak | Low PR-AUC | Struggled with noisy training |

➡️ **Conclusion:** Sparse Autoencoder generalizes best for fraud detection. :contentReference[oaicite:0]{index=0}

---

### 🔹 Variational Autoencoder (VAE) on Fashion-MNIST
- Encoder: 4 Conv2D layers → latent space (`z_mean`, `z_log_var`)  
- Latent space: **2D for visualization**  
- Decoder: 4 Conv2DTranspose layers (upsampling)  

✨ **Findings:**
- Latent space clusters aligned well with true clothing categories.  
- Demonstrated **unsupervised representation learning** with class-aware structure.  
- Enabled potential for **synthetic data generation and semantic interpolation**. :contentReference[oaicite:1]{index=1}

---

## ⚙️ Tech Stack
- **Frameworks**: PyTorch, Keras, TensorFlow (used in different parts)  
- **Libraries**: NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn  
- **Models**: Autoencoders (Vanilla, Deep, Sparse, Denoising), Variational Autoencoder (VAE)  
- **Metrics**: ROC-AUC, PR-AUC, Precision/Recall/F1, Reconstruction error distributions  

---


## ▶️ Quickstart
```bash
# 1. create environment
python -m venv .venv
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run notebooks
jupyter lab

