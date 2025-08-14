import os
from flask import Flask, request, jsonify
import gradio as gr
from video_utils import extract_audio, extract_frames
from transcriber import transcribe
from scene_analyzer import analyze_frames
from chat_engine import ask_question, detect_anomalies_text
import tempfile

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = "static/uploads"
app.config['FRAME_FOLDER'] = "static/frames"
app.config['AUDIO_PATH'] = "static/audio.wav"

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['FRAME_FOLDER'], exist_ok=True)

# Global variable to store processed data
processed_data = {}

@app.route("/")
def index():
    return jsonify({
        "message": "Video Analysis API is running",
        "endpoints": ["/upload", "/ask"],
        "gradio_interface": "Access the Gradio interface at port 7860"
    })

@app.route("/upload", methods=["POST"])
def handle_upload():
    """Handle video upload and processing"""
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        # Save video
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(video_path)

        # Process video
        extract_audio(video_path, app.config['AUDIO_PATH'])
        extract_frames(video_path, app.config['FRAME_FOLDER'])

        # Analyze content
        transcript = transcribe(app.config['AUDIO_PATH'])
        detections = analyze_frames(app.config['FRAME_FOLDER'])

        # Store results
        processed_data[video_path] = {
            "transcript": transcript,
            "detections": detections
        }

        return {
            "status": "success",
            "video_path": video_path,
            "transcript": transcript[:500] + "..." if len(transcript) > 500 else transcript,
            "detections": detections
        }

    except Exception as e:
        return {"error": str(e)}, 500

@app.route("/ask", methods=["POST"])
def handle_question():
    """Handle questions about the video"""
    data = request.get_json()
    if not data or 'video_path' not in data or 'question' not in data:
        return {"error": "Missing video_path or question"}, 400

    video_path = data['video_path']
    if video_path not in processed_data:
        return {"error": "Video not processed yet"}, 404

    try:
        answer = ask_question(
            question=data['question'],
            transcript=processed_data[video_path]['transcript'],
            detections=processed_data[video_path]['detections']
        )
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}, 500

def process_video(video_file, action, question=None):
    """Core video processing function used by both flows"""
    if video_file is None:
        return "Please record or upload a video file.", None
    
    try:
        # Create a temporary file for webcam recordings
        if isinstance(video_file, str) and video_file.startswith("data:video"):
            import base64
            video_data = video_file.split(",")[1]
            video_bytes = base64.b64decode(video_data)
            temp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            temp_video.write(video_bytes)
            video_path = temp_video.name
            temp_video.close()
        else:
            video_path = video_file
        
        # Extract audio and frames
        audio_path = app.config['AUDIO_PATH']
        frame_folder = app.config['FRAME_FOLDER']
        
        extract_audio(video_path, audio_path)
        extract_frames(video_path, frame_folder)

        if action == "question":
            # Original question answering flow
            transcript = transcribe(audio_path)
            detections = analyze_frames(frame_folder)
            answer = ask_question(question, transcript, detections)
            return answer, None
        elif action == "anomaly":
            # New anomaly detection flow
            transcript = transcribe(audio_path)
            detections = analyze_frames(frame_folder)
            anomaly_result = detect_anomalies_text(transcript, detections)
            return None, anomaly_result
        
    except Exception as e:
        return f"Error processing video: {str(e)}", None
    finally:
        if 'temp_video' in locals():
            os.unlink(video_path)

# Create Gradio interface
with gr.Blocks(title="Video Analysis Chatbot") as demo:
    gr.Markdown("# 🎥 Video Analysis Chatbot")
    gr.Markdown("Record or upload a video and analyze its content!")
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(
                label="Record or Upload Video",
                sources=["webcam", "upload"],
                format="mp4"
            )
            question_input = gr.Textbox(
                label="Your Question", 
                placeholder="What happens in this video?",
                visible=True
            )
            with gr.Row():
                ask_btn = gr.Button("Ask Question", variant="primary")
                anomaly_btn = gr.Button("Detect Anomalies", variant="secondary")
        with gr.Column():
            answer_output = gr.Textbox(
                label="Answer", 
                lines=10,
                interactive=False
            )
            anomaly_output = gr.Textbox(
                label="Anomaly Detection Result",
                lines=10,
                interactive=False,
                visible=False
            )

    def toggle_ui(action):
        """Toggle UI elements based on action"""
        if action == "question":
            return {
                question_input: gr.update(visible=True),
                answer_output: gr.update(visible=True),
                anomaly_output: gr.update(visible=False)
            }
        else:
            return {
                question_input: gr.update(visible=False),
                answer_output: gr.update(visible=False),
                anomaly_output: gr.update(visible=True)
            }

    ask_btn.click(
        fn=toggle_ui,
        inputs=gr.State("question"),
        outputs=[question_input, answer_output, anomaly_output]
    ).then(
        fn=process_video,
        inputs=[video_input, gr.State("question"), question_input],
        outputs=[answer_output, anomaly_output]
    )

    anomaly_btn.click(
        fn=toggle_ui,
        inputs=gr.State("anomaly"),
        outputs=[question_input, answer_output, anomaly_output]
    ).then(
        fn=process_video,
        inputs=[video_input, gr.State("anomaly"), gr.State(None)],
        outputs=[answer_output, anomaly_output]
    )

if __name__ == "__main__":
    import threading
    import time
    
    # Run Flask in a separate thread
    def run_flask():
        app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
    
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    
    # Give Flask a moment to start
    time.sleep(2)
    
    print("\n" + "="*50)
    print("🚀 SERVICES STARTED")
    print("="*50)
    print("📡 Flask API: http://127.0.0.1:5000")
    print("🎨 Gradio UI: http://127.0.0.1:7860")
    print("="*50 + "\n")
    
    # Run Gradio in main thread
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )