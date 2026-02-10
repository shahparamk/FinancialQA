"""
Complete Gradio UI for Financial Q&A Assistant
Loads model directly - no separate backend needed!

USAGE:
1. Update MODEL_PATH to point to your downloaded model
2. Run: python gradio_ui.py
3. Open the URL shown in terminal (e.g., http://127.0.0.1:7860)
"""

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import pandas as pd
import os

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_PATH = "./finqa-config2/final_model"  # UPDATE THIS PATH
MAX_LENGTH = 256

# ============================================================================
# GLOBAL VARIABLES
# ============================================================================
model = None
tokenizer = None
device = None

# ============================================================================
# MODEL LOADING
# ============================================================================
def load_model_once():
    """Load model if not already loaded"""
    global model, tokenizer, device
    
    if model is not None:
        return "✅ Model already loaded"
    
    try:
        if not os.path.exists(MODEL_PATH):
            return f"❌ Model not found at {MODEL_PATH}. Please download and update path."
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        if device.type == "cpu":
            model = model.to(device)
        
        model.eval()
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id
        
        return f"✅ Model loaded successfully!\nDevice: {device}\nVocab: {len(tokenizer)}"
        
    except Exception as e:
        return f"❌ Error loading model: {str(e)}"

# ============================================================================
# INFERENCE FUNCTION
# ============================================================================
def format_prompt(question):
    """Format question as prompt"""
    return f"""### Instruction:
You are a financial analyst assistant. Answer the following question about financial earnings and reports with precise, accurate information.

### Question:
{question}

### Answer:
"""

def generate_answer(question, temperature=0.7, max_tokens=80):
    """Generate answer using fine-tuned model"""
    global model, tokenizer, device
    
    # Check if model is loaded
    if model is None:
        return "⚠️ Please load the model first using the 'Load Model' button above."
    
    if not question.strip():
        return "⚠️ Please enter a question."
    
    try:
        prompt = format_prompt(question)
        
        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=200,
            padding=False
        )
        
        # Verify tokens
        if inputs['input_ids'].max() >= len(tokenizer):
            return "❌ Invalid token detected"
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
            )
        
        # Decode
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer
        if "### Answer:" in generated:
            answer = generated.split("### Answer:")[-1].strip()
        else:
            answer = generated[len(prompt):].strip()
        
        # Truncate if needed
        if len(answer) > 200:
            answer = answer[:200] + "..."
        
        return answer if answer else "No answer generated"
        
    except Exception as e:
        return f"❌ Generation error: {str(e)}"

# ============================================================================
# LOAD COMPARISON DATA (if available)
# ============================================================================
def load_comparison_data():
    """Load comparison data if CSV exists"""
    try:
        if os.path.exists('config_comparison.csv'):
            df = pd.read_csv('config_comparison.csv')
            return df.to_html(index=False, classes='comparison-table')
        return "Comparison data not found"
    except:
        return "Error loading comparison data"

def load_error_analysis():
    """Load error analysis if CSV exists"""
    try:
        if os.path.exists('complete_error_analysis.csv'):
            df = pd.read_csv('complete_error_analysis.csv')
            # Show first 10 rows
            return df.head(10).to_html(index=False, classes='error-table')
        return "Error analysis data not found"
    except:
        return "Error loading error analysis"

# ============================================================================
# CREATE GRADIO INTERFACE
# ============================================================================

# Custom CSS for better styling
custom_css = """
.gradio-container {
    background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 100%);
}
.comparison-table, .error-table {
    width: 100%;
    border-collapse: collapse;
    background: white;
    border-radius: 8px;
}
.comparison-table th, .error-table th {
    background: #3b82f6;
    color: white;
    padding: 12px;
    text-align: left;
}
.comparison-table td, .error-table td {
    padding: 10px;
    border-bottom: 1px solid #e5e7eb;
}
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="Financial Q&A Assistant") as demo:
    gr.Markdown("""
    # 💰 Financial Q&A Assistant
    ## Powered by Fine-Tuned GPT-2 (Config 2: Higher LR)
    **Best Configuration:** Learning Rate = 5e-4, LoRA Rank = 8, Eval Loss = 1.1431
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            # Model loading section
            gr.Markdown("### 🔧 Step 1: Load Model")
            with gr.Row():
                load_btn = gr.Button("🚀 Load Model", variant="primary", size="lg")
                load_status = gr.Textbox(
                    label="Status",
                    value="Click 'Load Model' to start",
                    interactive=False,
                    lines=3
                )
            
            load_btn.click(fn=load_model_once, outputs=load_status)
            
            gr.Markdown("---")
            
            # Main Q&A interface
            gr.Markdown("### 💬 Step 2: Ask Questions")
            
            with gr.Row():
                with gr.Column():
                    question_input = gr.Textbox(
                        label="📝 Financial Question",
                        placeholder="e.g., What was the total revenue in 2023?",
                        lines=4
                    )
                    
                    with gr.Accordion("⚙️ Advanced Settings", open=False):
                        with gr.Row():
                            temperature_slider = gr.Slider(
                                minimum=0.1,
                                maximum=1.0,
                                value=0.7,
                                step=0.1,
                                label="Temperature"
                            )
                            max_tokens_slider = gr.Slider(
                                minimum=30,
                                maximum=150,
                                value=80,
                                step=10,
                                label="Max Tokens"
                            )
                    
                    generate_btn = gr.Button("💡 Generate Answer", variant="primary", size="lg")
                    
                    answer_output = gr.Textbox(
                        label="📊 Answer",
                        lines=8,
                        interactive=False
                    )
                    
                    # Example questions
                    gr.Examples(
                        examples=[
                            ["What is the total revenue?"],
                            ["What was the operating income?"],
                            ["How much was the interest expense?"],
                            ["What is the profit margin?"],
                            ["What was the year-over-year growth?"]
                        ],
                        inputs=question_input
                    )
        
        with gr.Column(scale=1):
            # Model information
            gr.Markdown("### 📊 Model Information")
            model_info = gr.Dataframe(
                value=pd.DataFrame({
                    'Metric': ['Model', 'Parameters', 'Fine-tuning', 'Dataset', 'Config', 'Eval Loss'],
                    'Value': ['GPT-2 Small', '124M', 'LoRA', 'FinQA', 'Config 2', '1.1431']
                }),
                interactive=False,
                headers=['Metric', 'Value']
            )
            
            gr.Markdown("### 📈 Quick Stats")
            stats = gr.Dataframe(
                value=pd.DataFrame({
                    'Metric': ['BLEU', 'ROUGE-1', 'ROUGE-L', 'Exact Match'],
                    'Score': [0.0000, 0.0185, 0.0163, 0.0000]
                }),
                interactive=False,
                headers=['Metric', 'Score']
            )
    
    # Connect generate button
    generate_btn.click(
        fn=generate_answer,
        inputs=[question_input, temperature_slider, max_tokens_slider],
        outputs=answer_output
    )
    
    # Additional tabs for comparison and error analysis
    with gr.Tab("📊 Configuration Comparison"):
        gr.Markdown("### Training Configuration Results")
        comparison_html = gr.HTML(load_comparison_data())
    
    with gr.Tab("🔍 Error Analysis"):
        gr.Markdown("### Sample Error Analysis (First 10 rows)")
        error_html = gr.HTML(load_error_analysis())
    
    with gr.Tab("ℹ️ Instructions"):
        gr.Markdown("""
        ## How to Use
        
        ### Setup
        1. **Update `MODEL_PATH`** in this script to point to your downloaded model folder
        2. **Install dependencies**: `pip install gradio transformers torch peft pandas`
        3. **Run**: `python gradio_ui.py`
        
        ### Using the Interface
        1. Click **"🚀 Load Model"** button (only needed once)
        2. Enter your financial question
        3. Click **"💡 Generate Answer"** or press Enter
        4. Adjust temperature/max tokens in Advanced Settings if needed
        
        ### Tips
        - **Temperature**: Lower (0.3-0.5) = more focused, Higher (0.7-1.0) = more creative
        - **Max Tokens**: Controls answer length
        - Use **Example Questions** for quick testing
        
        ### Keyboard Shortcuts
        - `Ctrl+Enter` in question box to generate
        
        ### Integration with React UI
        If you want to use the React UI instead:
        1. Keep this Flask backend running
        2. Update the React UI's `generateAnswer` function to call this API
        3. Use `fetch('http://localhost:5000/generate', ...)` in React
        """)

# ============================================================================
# LAUNCH
# ============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("STARTING GRADIO INTERFACE")
    print("=" * 80)
    print(f"Model path: {MODEL_PATH}")
    print("=" * 80 + "\n")
    
    # Launch with share=True to get public URL
    demo.launch(
        share=True,  # Creates public URL (expires in 72 hours)
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )