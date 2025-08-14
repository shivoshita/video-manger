from langchain_community.llms import Ollama

llm = Ollama(
    model="mistral",
    temperature=0.3,
    num_ctx=2048,
    num_thread=4,
    repeat_penalty=1.1
)

def ask_question(question, transcript, detections):
    # Combine all context into a single prompt
    context = f"""
    VIDEO TRANSCRIPT:
    {transcript}
    
    OBJECT DETECTIONS:
    {detections}
    """
    
    prompt = f"""
    Based on this video context:
    {context}
    
    Answer this question:
    {question}
    """
    
    try:
        response = llm.invoke(prompt)
        return response
    except Exception as e:
        return f"Error generating response: {str(e)}"

def detect_anomalies_text(transcript, detections):
    """Detect anomalies in video content and return text description"""
    prompt = f"""
    Analyze this video content and identify any anomalies or unusual occurrences:
    
    VIDEO TRANSCRIPT:
    {transcript}
    
    OBJECT DETECTIONS:
    {detections}
    
    Provide a detailed analysis of any anomalies found in the video.
    Consider these aspects:
    1. Unusual objects or unexpected objects in the scene
    2. Sudden changes in the environment
    3. Abnormal patterns in object movements
    4. Any other irregularities
    
    Format your response as:
    - First describe the normal context of the video
    - Then list and describe any anomalies found
    - Finally provide a summary of the anomalies
    """
    
    try:
        response = llm.invoke(prompt)
        return response
    except Exception as e:
        return f"Error detecting anomalies: {str(e)}"