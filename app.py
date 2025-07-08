import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

# Modeli ve tokenizer'ı başta yükle
model = AutoModelForSequenceClassification.from_pretrained("savasy/bert-base-turkish-sentiment-cased")
tokenizer = AutoTokenizer.from_pretrained("savasy/bert-base-turkish-sentiment-cased")

# Pipeline'ı 1 kez oluştur (her çağrıda yeniden oluşturmak yavaşlatır)
pipe = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

# Fonksiyon: metin → duygu etiketi
def analyze(text):
    result = pipe(text)[0]
    return f"{result['label']} ({round(result['score']*100, 2)}%)"

# Gradio arayüzü
iface = gr.Interface(fn=analyze,
                     inputs=gr.Textbox(placeholder="Lütfen cümle giriniz...", lines=4),
                     outputs="text",
                     title="Türkçe Duygu Analizi")
iface.launch()