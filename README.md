# Sleep Apnea Detection using CNN–LSTM (PhysioNet Apnea‑ECG)

This repository implements a **CNN–LSTM–based sleep apnea detection system** 
using the **PhysioNet Apnea‑ECG Database**. The model learns patterns from 
ECG‑derived signals to classify **apnea vs normal** events on a per‑segment basis.

All experiments, training, evaluation, and visualizations are contained in the Jupyter notebook:

- `apnea_cnn_lstm.ipynb`


## 📌 Highlights

- Uses the **PhysioNet / Apnea‑ECG** benchmark dataset
- Hybrid **CNN + LSTM** architecture for time‑series classification
- Segment‑level apnea detection (binary classification)


## 🗂 Dataset: PhysioNet Apnea‑ECG

Source: PhysioNet – Apnea‑ECG Database
https://physionet.org/content/apnea-ecg/

- 70 overnight ECG recordings
- Sampling rate: 100 Hz
- Expert annotations for apnea events
- Standard benchmark for sleep apnea detection research

### Data Preparation 

1. ECG signals are segmented into **fixed‑length windows**
2. Each segment is labeled as:
   - `0` → Normal
   - `1` → Apnea
3. Signals are normalized before model input


## 🧠 Model Architecture

The model is implemented in **TensorFlow / Keras** and operates on **1‑minute ECG segments**.

### Input Configuration

- Sampling rate: **100 Hz** (PhysioNet Apnea‑ECG standard)
- Window length: **6000 samples**
- Segment duration: **60 seconds**
- Input tensor shape: (samples, 6000, 1)


### Pre‑processing

For every 1‑minute ECG segment:
* Mean = 0
* Standard Deviation = 1

This is applied **per segment** using `sklearn.preprocessing.scale()` to remove baseline bias.

### Labels

- `0` → Normal breathing
- `1` → Apnea event

Labels are derived directly from the PhysioNet minute‑level annotations (`'A'` → apnea).

|------------------|----------------------|
| Optimizer        | Adam                 |
| Learning Rate    | 0.001                |
| Loss Function    | Binary Cross‑Entropy |
| Batch Size       | 64                   |
| Epochs           | 20                   |
| Validation Split | 20%                  |
|------------------|----------------------|


## ▶️ Running the Project

### 1️⃣ Dataset Setup (Required)

Download and extract the **PhysioNet Apnea‑ECG** dataset so that the directory contains folders such as:

```text
a01/  a02/  ...  a20/
b01/  ...  b05/
c01/  ...  c10/
```

Update the dataset path in the notebook:

```python
data_path = "/path/to/apnea_data"
```

### 2️⃣ Install Dependencies

```bash
pip install wfdb numpy tqdm scikit-learn tensorflow matplotlib
```

### 3️⃣ Run Notebook

```bash
jupyter notebook apnea_cnn_lstm.ipynb
```

All preprocessing, training, and plotting are executed sequentially.


## 📊 Results

|-----------|----------------------|
| Accuracy  | 92.86%               |
|-----------|----------------------|


## 📈 Visualizations

The notebook generates the following plots:

- [Training vs Validation Accuracy](figures/cnn-lstm-model-accuracy.png)
- [Hypnogram Night Sample](figures/ai-generated-hypnogram-patient-x01.png)
- [Event Timeline - Prediction vs Ground Truth](figures/ai-prediction-vs-gnd-truth-record-a3.png)
- [Model Performance Analysis](figures/model-performance-analysis-record-a3.png)


## 🚀 Future Work

- Attention‑based LSTM or Transformer encoder
- Multi‑modal input (ECG + SpO₂)


## 🤝 Acknowledgements

- PhysioNet 



