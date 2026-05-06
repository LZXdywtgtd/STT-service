"""
情感识别模型下载脚本
由 install.ps1 调用
"""
import os
import sys

def download_emotion_model():
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    from transformers import Wav2Vec2ForSequenceClassification

    model_name = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
    model_dir = os.path.join(os.path.dirname(__file__), "models", "emotion")

    print(f"Downloading emotion model to {model_dir}...")
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_name,
        cache_dir=model_dir
    )
    print("SUCCESS")

if __name__ == "__main__":
    try:
        download_emotion_model()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)