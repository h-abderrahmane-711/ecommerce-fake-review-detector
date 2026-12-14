import gradio as gr
from app.config import SAMPLE_REVIEWS
from app.predictor import FakeReviewDetector


CUSTOM_CSS = """
/* Override Gradio dark-mode CSS variables globally */
:root, .dark, body, .gradio-container {
    --body-background-fill: #f4f7fb !important;
    --body-text-color: #0f172a !important;
    --body-text-color-subdued: #475569 !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f8fafc !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #e2e8f0 !important;
    --block-label-background-fill: #eef2ff !important;
    --block-label-text-color: #4338ca !important;
    --block-title-text-color: #0f172a !important;
    --input-background-fill: #f8fafc !important;
    --input-border-color: #cbd5e1 !important;
    --border-color-primary: #e2e8f0 !important;
    --color-accent: #4f46e5 !important;
    --checkbox-background-color-selected: #4f46e5 !important;
    --checkbox-border-color-selected: #4f46e5 !important;
    background-color: #f4f7fb !important;
    color: #0f172a !important;
}

.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 24px 16px !important;
}

/* Top Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #ffffff 0%, #eef2ff 55%, #e0e7ff 100%);
    border: 1px solid #c7d2fe;
    border-radius: 24px;
    padding: 28px 32px;
    margin-bottom: 14px;
    box-shadow: 0 8px 24px rgba(79, 70, 229, 0.06);
}

.hero-badge {
    display: inline-block;
    background-color: #4f46e5;
    color: #ffffff;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 14px;
    border-radius: 9999px;
    margin-bottom: 12px;
}

.hero-title {
    margin: 0 0 8px 0 !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    line-height: 1.25 !important;
}

.hero-subtitle {
    margin: 0 !important;
    font-size: 15px !important;
    color: #475569 !important;
    line-height: 1.6 !important;
}

/* Elevated White Cards */
.panel-card {
    background-color: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 22px !important;
    padding: 24px !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
}

.panel-card h3, .panel-card p, .panel-card li, .panel-card span, .panel-card em, .panel-card strong {
    color: #1e293b !important;
}

/* Tabs */
.tab-nav {
    border-bottom: 1px solid #e2e8f0 !important;
    margin-bottom: 16px !important;
}

.tab-nav button {
    color: #475569 !important;
    font-weight: 600 !important;
    border-radius: 12px 12px 0 0 !important;
    padding: 10px 20px !important;
}

.tab-nav button.selected {
    color: #4f46e5 !important;
    border-bottom: 2px solid #4f46e5 !important;
    background-color: #eef2ff !important;
}

/* Textboxes & Dropdowns (exclude radio/checkbox inputs!) */
textarea, input[type="text"], .gr-box, .gr-form, .gr-panel, [data-testid="textbox"], [data-testid="file"] {
    border-radius: 16px !important;
    background-color: #f8fafc !important;
    color: #0f172a !important;
}

fieldset.gr-box, .wrap {
    background-color: #ffffff !important;
    border-radius: 16px !important;
}

/* Clear, unmistakable Radio Pill Selection */
label[data-testid*="radio"] {
    background-color: #f8fafc !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 14px !important;
    color: #334155 !important;
    padding: 10px 16px !important;
    transition: all 0.15s ease !important;
}

label[data-testid*="radio"].selected,
label[data-testid*="radio"]:has(input:checked) {
    background-color: #eef2ff !important;
    border: 2px solid #4f46e5 !important;
    color: #312e81 !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(79, 70, 229, 0.14) !important;
}

input[type="radio"] {
    appearance: auto !important;
    -webkit-appearance: radio !important;
    accent-color: #4f46e5 !important;
    width: 17px !important;
    height: 17px !important;
    margin-right: 8px !important;
    cursor: pointer !important;
}

/* Pill Primary & Secondary Buttons */
button.primary {
    border-radius: 9999px !important;
    background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    padding: 12px 28px !important;
    border: none !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.25) !important;
}

button.primary:hover {
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.35) !important;
    transform: translateY(-1px);
}

button.secondary {
    border-radius: 9999px !important;
    background-color: #eef2ff !important;
    color: #3730a3 !important;
    border: 1px solid #c7d2fe !important;
    font-weight: 600 !important;
}

/* File preview & inline code pills */
table.file-preview, table.file-preview tr, table.file-preview td, .file-preview-holder {
    background-color: #f1f5f9 !important;
    color: #0f172a !important;
    border-radius: 14px !important;
}

code {
    background-color: #eef2ff !important;
    color: #4338ca !important;
    padding: 2px 7px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}
"""


# Labeled sample presets so full text loads cleanly without horizontal truncation
SAMPLE_PRESETS = {
    "Sample 1 — Synthetic Praise (Stroller)": SAMPLE_REVIEWS[0][0],
    "Sample 2 — Authentic Customer Review (Stroller)": SAMPLE_REVIEWS[1][0],
    "Sample 3 — Synthetic Praise (Blender)": SAMPLE_REVIEWS[2][0],
    "Sample 4 — Authentic Customer Review (Replacement Lid)": SAMPLE_REVIEWS[3][0],
}


def load_preset(preset_name: str) -> str:
    return SAMPLE_PRESETS.get(preset_name, "")


def build_ui(detector: FakeReviewDetector) -> tuple[gr.Blocks, gr.themes.Base, str]:
    model_options = detector.get_available_models()

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
        spacing_size="md",
    )

    with gr.Blocks(title="E-Commerce Fake Review Detector") as demo:
        # Clean Top Hero Card
        gr.HTML(
            """
            <div class="hero-banner">
                <span class="hero-badge">AI Authenticity Verification</span>
                <h1 class="hero-title">E-Commerce Fake Review Detector</h1>
                <p class="hero-subtitle">
                    Detect synthetic or deceptive product reviews in real time using a fine-tuned
                    <strong>DistilBERT</strong> transformer (<strong>98.50% F1</strong> · <strong>0.9985 ROC-AUC</strong>)
                    or benchmark against <strong>Linear SVM + TF-IDF</strong>.
                </p>
            </div>
            """
        )

        with gr.Tabs():
            # ==========================================
            # Tab 1: Single Review Inspector
            # ==========================================
            with gr.Tab("Single Review Inspector"):
                with gr.Row(equal_height=False):
                    # Left Card: Review Input & Model Selection
                    with gr.Column(scale=3, elem_classes="panel-card"):
                        gr.Markdown("### 1. Review Input")

                        with gr.Row():
                            preset_dropdown = gr.Dropdown(
                                choices=list(SAMPLE_PRESETS.keys()),
                                value=None,
                                label="Load a Quick Test Sample (Optional)",
                                scale=3,
                            )
                            load_sample_btn = gr.Button("Load Sample", variant="secondary", scale=1)

                        text_input = gr.Textbox(
                            lines=6,
                            label="Customer Review",
                            placeholder="Paste or type an e-commerce product review here...",
                        )
                        model_selector = gr.Radio(
                            choices=model_options,
                            value=model_options[0],
                            label="Inference Engine",
                        )
                        analyze_btn = gr.Button("Analyze Review", variant="primary", size="lg")

                    # Right Card: Prediction Results & Linguistic Diagnostics
                    with gr.Column(scale=2, elem_classes="panel-card"):
                        gr.Markdown("### 2. Detection Results")
                        label_output = gr.Label(
                            num_top_classes=2,
                            label="Confidence Breakdown",
                        )
                        details_output = gr.Markdown(
                            value="*Submit a review on the left to inspect confidence scores, latency, and linguistic cues.*"
                        )

                # Load sample either via dropdown change or button click
                preset_dropdown.change(fn=load_preset, inputs=preset_dropdown, outputs=text_input)
                load_sample_btn.click(fn=load_preset, inputs=preset_dropdown, outputs=text_input)

                analyze_btn.click(
                    fn=detector.predict_single,
                    inputs=[text_input, model_selector],
                    outputs=[label_output, details_output],
                )

            # ==========================================
            # Tab 2: Batch CSV Scoring
            # ==========================================
            with gr.Tab("Batch CSV Scoring"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes="panel-card"):
                        gr.Markdown(
                            "### Upload Dataset\n"
                            "Select a `.csv` file containing a **`text`** column to score multiple reviews at once."
                        )
                        csv_input = gr.File(label="Reviews CSV File", file_types=[".csv"])
                        batch_btn = gr.Button("Run Batch Scoring", variant="primary", size="lg")

                    with gr.Column(scale=1, elem_classes="panel-card"):
                        gr.Markdown("### Batch Output")
                        batch_status = gr.Markdown(
                            value="*Upload a CSV file and click **Run Batch Scoring** to generate predictions.*"
                        )
                        csv_output = gr.File(label="Download Scored Results (.csv)")

                batch_btn.click(
                    fn=detector.predict_batch_csv,
                    inputs=csv_input,
                    outputs=[csv_output, batch_status],
                )

    return demo, theme, CUSTOM_CSS