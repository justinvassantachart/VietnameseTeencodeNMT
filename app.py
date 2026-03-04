import gradio as gr
from transformers import pipeline

# Load the model
classifier = pipeline("sentiment-analysis")

# Define a function for the UI to call
def analyze_sentiment(text):
    result = classifier(text)[0]
    return f"Label: {result['label']} | Confidence: {round(result['score'], 4)}"

# Create the web interface
demo = gr.Interface(
    fn=analyze_sentiment,
    inputs="text",
    outputs="text",
    title="Sentiment Analyzer",
    description="Enter a sentence to see if it's positive or negative!"
)

demo.launch()