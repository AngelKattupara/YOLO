# 🐟 Underwater Fish Detection

A deep learning-powered web application for detecting and classifying fish in underwater images and videos using **YOLOv11**. The app runs two trained models simultaneously — one trained on the **Brackish Water dataset** and another on the **URPC dataset** — and compares their detections side by side.

Built with **Streamlit**, this project was developed as a college final year project exploring underwater object detection for marine research and fishery monitoring.

---

## 🎯 Features

- 📷 **Image Detection** — Upload JPG/PNG and get instant fish detections from both models
- 🎥 **Video Detection** — Process MP4/AVI/MOV videos frame by frame with annotated output
- 📊 **Performance Metrics** — View mAP@50, mAP@50-95, latency, FPS, FLOPs, and parameters
- 📉 **Training Curves** — Visualize training vs validation loss for both models
- 📥 **Downloadable Results** — Export detection results as CSV and processed video as MP4
- 🔁 **Dual Model Comparison** — Brackish Water model vs URPC model, side by side

---

## 🧠 Models

| Model | Dataset | mAP@50 | mAP@50-95 | Parameters |
|-------|---------|--------|-----------|------------|
| `best.pt` | Brackish Water | **0.936** | **0.671** | ~11.1M |
| `best_2_c.pt` | URPC | **0.683** | **0.357** | ~11.1M |

Both models are based on the **YOLOv11** architecture, fine-tuned for underwater fish detection.

## 🗂️ Project Structure

```
underwater-fish-detection/
│
├── app.py                    # Main Streamlit application
├── best.pt                   # Trained YOLOv11 model (Brackish Water dataset)
├── best_2_c.pt               # Trained YOLOv11 model (URPC dataset)
├── results.csv               # Training metrics — Model 1 (Brackish)
├── results_2.csv             # Training metrics — Model 2 (URPC)
├── results_2_combined.csv    # Combined training metrics — Model 2
├── urpc_result_2.csv         # URPC validation results
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/AngelKattupara/underwater-fish-detection.git
cd underwater-fish-detection

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download model weights (see section above) and place in project root

# 5. Run the app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📦 Dependencies

See [`requirements.txt`](requirements.txt) for the full list. Key libraries:

- [`ultralytics`](https://github.com/ultralytics/ultralytics) — YOLOv11 model loading and inference
- [`streamlit`](https://streamlit.io/) — Web application framework
- [`torch`](https://pytorch.org/) — Deep learning backend
- [`opencv-python`](https://opencv.org/) — Video processing
- [`thop`](https://github.com/Lyken17/pytorch-OpCounter) — FLOPs/parameter counting

---

## 📊 Datasets

| Dataset | Description | Link |
|---------|-------------|------|
| **Brackish** | Underwater footage from Danish brackish water environments | [Kaggle](https://www.kaggle.com/datasets/aalborguniversity/brackish-dataset) |
| **URPC** | Underwater Robot Professional Contest dataset | [URPC](http://www.urpc.org.cn/) |

---

## 🖥️ Usage

1. Launch the app with `streamlit run app.py`
2. Upload an **image** (JPG, PNG, JPEG) or **video** (MP4, AVI, MOV)
3. Both models will run automatically and display results in two columns
4. View detection boxes, class distribution, and performance metrics
5. Download the results CSV or the processed video

---

## 📈 Results

Training was done for **30 epochs** on the Brackish dataset and **46 epochs** on the URPC dataset. The Brackish model achieved strong performance with a final mAP@50 of **0.936**, while the URPC model reached **0.683** mAP@50, reflecting the greater variety and complexity of the URPC dataset.

---

## 🛠️ Tech Stack

- **Model**: YOLOv11 (Ultralytics)
- **Framework**: Streamlit
- **Language**: Python 3.9+
- **Libraries**: PyTorch, OpenCV, Pandas, Matplotlib, Seaborn

---

## 🤝 Contributing

This is a college project, but contributions are welcome! Feel free to open issues or submit pull requests.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

Made with ❤️ as a college final year project.  
Feel free to connect on [LinkedIn](https://www.linkedin.com/in/angel-in-tech) or reach out via [GitHub](https://github.com/AngelKattupara).
