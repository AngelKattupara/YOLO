import streamlit as st
import torch
from PIL import Image
import numpy as np
import tempfile
import cv2
import pandas as pd
import time
from ultralytics import YOLO 
from thop import profile  
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Load the trained YOLO model
@st.cache_resource
def load_models():
    return YOLO("./best.pt"), YOLO("./best_2_c.pt")

model_brackish, model_urpc = load_models()

# Calculate FLOPs and Parameters for both models
def calculate_model_stats(model):
    dummy_input = torch.randn(1, 3, 640, 640)
    flops, params = profile(model.model, inputs=(dummy_input,))
    return flops, params

# Calculate stats for both models
flops_brackish, params_brackish = calculate_model_stats(model_brackish)
flops_urpc, params_urpc = calculate_model_stats(model_urpc)

# Load mAP values from csv(if available)
def get_map_values(results_file):
    if os.path.exists(results_file):
        df = pd.read_csv(results_file)
        if "metrics/mAP50(B)" in df.columns and "metrics/mAP50-95(B)" in df.columns:
            map50 = df["metrics/mAP50(B)"].iloc[-1]
            map5090 = df["metrics/mAP50-95(B)"].iloc[-1]
            return round(map50, 4), round(map5090, 4)
    return "N/A", "N/A"

# Calculate performance metrics
def calculate_performance_metrics(processing_time, num_detections, flops, params, map50, map5090):
    latency = (processing_time / max(1, num_detections)) * 1000  # ms/frame
    inference_speed = 1000 / latency if latency > 0 else 0  # FPS
    
    metrics = {
        "Metric": ["mAP@50", "mAP@50-90", "Latency (ms/frame)", "Inference Speed (FPS)", "FLOPs (G)", "Parameters (M)"],
        "Value": [
            f"{map50:.3f}" if map50 != "N/A" else "N/A", 
            f"{map5090:.3f}" if map5090 != "N/A" else "N/A", 
            f"{latency:.2f}",  # Latency in ms/frame
            f"{inference_speed:.2f}",  # FPS
            f"{flops / 1e9:.2f}",  # FLOPs in G
            f"{params / 1e6:.2f}"  # Parameters in M
        ]
    }
    return pd.DataFrame(metrics)

map50_brackish, map5090_brackish = get_map_values("results.csv")
map50_urpc, map5090_urpc = get_map_values("results_2.csv")

def create_confusion_matrix(df_results):
    """
    Shows distribution of detected classes and their confidence scores
    """
    if df_results.empty:
        return None
    
    # Get class counts
    class_counts = df_results['Class'].value_counts()
    
    # Create matrix
    classes = class_counts.index
    matrix = np.zeros((len(classes), len(classes)))
    
    # Fill diagonal with actual counts (simplified version)
    for i, cls in enumerate(classes):
        matrix[i][i] = class_counts[cls]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, 
                annot=True, 
                fmt='g', 
                xticklabels=classes, 
                yticklabels=classes,
                cmap='Blues')
    plt.title('Detection Distribution by Class')
    plt.ylabel('Detected Class')
    plt.xlabel('Count')
    
    return fig
# Function to plot Training vs. Validation Loss
def plot_loss_curves(results_csv):
    if os.path.exists(results_csv):
        df = pd.read_csv(results_csv)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if "train/box_loss" in df.columns and "val/box_loss" in df.columns:
            ax.plot(df.index, df["train/box_loss"], label="Train Box Loss", color="blue")
            ax.plot(df.index, df["val/box_loss"], label="Val Box Loss", color="red", linestyle="--")
        
        if "train/cls_loss" in df.columns and "val/cls_loss" in df.columns:
            ax.plot(df.index, df["train/cls_loss"], label="Train Cls Loss", color="green")
            ax.plot(df.index, df["val/cls_loss"], label="Val Cls Loss", color="orange", linestyle="--")
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training and Validation Loss")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
        
        return fig
    return None

# Function to display paginated results
def display_paginated_results(df, model_name):
    if df.empty:
        st.write(f"⚠️ No fish detected by {model_name}!")
        return
    st.write("#### Class Distribution")
    conf_matrix = create_confusion_matrix(df)
    if conf_matrix:
        st.pyplot(conf_matrix)        
    # Add download button for CSV
    st.download_button(
        f"⬇️ Download {model_name} Results CSV",
        df.to_csv(index=False).encode('utf-8'),
        f"{model_name.lower().replace(' ', '_')}_detections.csv",
        "text/csv"
    )
    
    # Show initial 10 rows
    st.write("Detection Details (First 10 rows):")
    st.table(df.head(10))
    
    # Add "Show More" button
    if len(df) > 10:
        show_all = st.button(f"👀 Show All {len(df)} Detections", key=f"show_all_{model_name}")
        if show_all:
            st.write("All Detections:")
            st.table(df)


st.title("🐟 Underwater Fish Detection")
st.write("Upload an **image** or **video** to detect fish using YOLOv11.")

# File uploader (image & video)
uploaded_file = st.file_uploader("Upload an image or video", type=["jpg", "png", "jpeg", "mp4", "avi", "mov"])

def process_results(results):
    detection_data = []
    for result in results:
        for box in result.boxes:
            detection_data.append({
                "Class": result.names[box.cls.item()],
                "Confidence": f"{box.conf.item():.2f}",
            })
    return pd.DataFrame(detection_data)


if uploaded_file is not None:
    file_type = uploaded_file.type

    # IMAGE Processing
    if "image" in file_type:
        image = Image.open(uploaded_file)
        st.image(image, caption="📷 Uploaded Image", use_container_width=True)

        # Convert image to numpy
        image_np = np.array(image)
        # Process with both models
        start_time_brackish = time.time()
        results_brackish = model_brackish(image_np)
        processing_time_brackish = time.time() - start_time_brackish
        
        start_time_urpc = time.time()
        results_urpc = model_urpc(image_np)
        processing_time_urpc = time.time() - start_time_urpc
        
        # Display results for both models side by side
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Brackish Model Results")
            st.image(results_brackish[0].plot(), caption="Brackish Water Detection", use_container_width=True)
            df_brackish = process_results(results_brackish)
            
            if df_brackish.empty:
                st.write("⚠️ No fish detected by Brackish Water model!")
            else:
                display_paginated_results(df_brackish, "Brackish Water Model")
            
            st.write("#### Model Performance Metrics")
            st.table(calculate_performance_metrics(
                processing_time_brackish,
                len(df_brackish),
                flops_brackish,
                params_brackish,
                map50_brackish,
                map5090_brackish
            ))
        
        with col2:
            st.write("### URPC Model Results")
            st.image(results_urpc[0].plot(), caption="URPC Detection", use_container_width=True)
            df_urpc = process_results(results_urpc)
            
            if df_urpc.empty:
                st.write("⚠️ No fish detected by URPC model!")
            else:
               display_paginated_results(df_urpc, "URPC Model")
            st.write("#### Model Performance Metrics")
            st.table(calculate_performance_metrics(
                processing_time_urpc,
                len(df_urpc),
                flops_urpc,
                params_urpc,
                map50_urpc,
                map5090_urpc
            ))
    # VIDEO Processing
    elif "video" in file_type:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        tfile_path = tfile.name

        cap = cv2.VideoCapture(tfile_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter("output_video.mp4", fourcc, fps, (frame_width, frame_height))
        
        progress_bar = st.progress(0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        start_time = time.time()

        all_detections_brackish = []
        all_detections_urpc = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame with both models
            try:
                results_brackish = model_brackish(frame)
                results_urpc = model_urpc(frame)
                
                all_detections_brackish.extend(results_brackish)
                all_detections_urpc.extend(results_urpc)
                
                # Combine detections in single frame
                annotated_frame = frame.copy()
                annotated_frame = results_brackish[0].plot(img=annotated_frame)
                annotated_frame = results_urpc[0].plot(img=annotated_frame)
                
                out.write(annotated_frame)
            except Exception as e:
                st.error(f"Error processing frame {frame_count}: {str(e)}")
                continue
            
            frame_count += 1
            progress_bar.progress(frame_count / total_frames)
    
        processing_time = time.time() - start_time
        cap.release()
        out.release()
        
        # Clean up temporary file
        try:
            os.unlink(tfile_path)
        except:
            pass
        
        # Show video and results
        st.video("output_video.mp4")
        st.write("✅ Video Processing Complete!")
        st.download_button("⬇ Download Processed Video", open("output_video.mp4", "rb").read(), "processed_video.mp4")
        
        # Show results for both models
        col1, col2 = st.columns(2)
        

        with col1:
            st.write("### Brackish Model Results")
            df_brackish = process_results(all_detections_brackish)
            display_paginated_results(df_brackish, "Brackish Water Model")
            
            st.write("#### Model Performance Metrics")
            st.table(calculate_performance_metrics(
                processing_time,
                len(df_brackish),
                flops_brackish,
                params_brackish,
                map50_brackish,
                map5090_brackish
            ))

        with col2:
            st.write("### URPC Model Results")
            df_urpc = process_results(all_detections_urpc)
            display_paginated_results(df_urpc, "URPC Model")
            
            st.write("#### Model Performance Metrics")
            st.table(calculate_performance_metrics(
                processing_time,
                len(df_urpc),
                flops_urpc,
                params_urpc,
                map50_urpc,
                map5090_urpc
            ))
# Display Loss Curves
st.write("## Training and Validation Loss")

col1, col2 = st.columns(2)

with col1:
    st.write("### Model 1 Training")
    loss_fig_1 = plot_loss_curves("results.csv")
    if loss_fig_1:
        st.pyplot(loss_fig_1)
    else:
        st.info("Training data not found for Model 1")

with col2:
    st.write("### Model 2 Training")
    loss_fig_2 = plot_loss_curves("results_2_combined.csv")
    if loss_fig_2:
        st.pyplot(loss_fig_2)
    else:
        st.info("Training data not found for Model 2")
st.write("💡 **Tip:** Use a clear image/video for better detection results!")
