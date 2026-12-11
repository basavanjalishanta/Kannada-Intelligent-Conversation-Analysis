import json
import re
import threading


MODEL_ID = "Sarath0x8f/vakta-sentiment-indicbert-v2"
SENTIMENTS = ("Positive", "Negative", "Neutral")
MAX_TOKENS = 128

_classifier = None
_classifier_lock = threading.Lock()
_UNRECOGNIZED_TRANSCRIPT = re.compile(
    r"^\s*(?:🎵\s*)?.*\[Unrecognized Audio\]\s*$",
    re.IGNORECASE,
)

_SUPPORTED_SCRIPT_RANGES = (
    (0x0000, 0x024F),  # English and romanized Indic text
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),
    (0x08A0, 0x08FF),
    (0x0900, 0x097F),  # Devanagari
    (0x0980, 0x09FF),  # Bengali and Assamese
    (0x0A00, 0x0A7F),  # Gurmukhi
    (0x0A80, 0x0AFF),  # Gujarati
    (0x0B00, 0x0B7F),  # Odia
    (0x0B80, 0x0BFF),  # Tamil
    (0x0C00, 0x0C7F),  # Telugu
    (0x0C80, 0x0CFF),  # Kannada
    (0x0D00, 0x0D7F),  # Malayalam
)


class SentimentAnalysisError(RuntimeError):
    """Raised when the sentiment model cannot load or run."""


def _has_supported_text(text):
    letters = [character for character in text if character.isalpha()]
    return bool(letters) and all(
        any(start <= ord(character) <= end for start, end in _SUPPORTED_SCRIPT_RANGES)
        for character in letters
    )


def _get_classifier():
    global _classifier

    if _classifier is not None:
        return _classifier

    with _classifier_lock:
        if _classifier is not None:
            return _classifier

        try:
            import numpy as np
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import HfHubHTTPError
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise SentimentAnalysisError(
                "Sentiment dependencies are missing. Install requirements.txt."
            ) from exc

        try:
            config_path = hf_hub_download(MODEL_ID, filename="config.json")
            model_path = hf_hub_download(
                MODEL_ID,
                filename="onnx/model_int8.onnx",
            )
            with open(config_path, "r", encoding="utf-8") as config_file:
                config = json.load(config_file)

            id_to_label = {
                int(index): label.title()
                for index, label in config.get("id2label", {}).items()
            }
            if set(id_to_label.values()) != set(SENTIMENTS):
                raise ValueError("The configured model must have exactly three sentiment labels.")

            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
            session = ort.InferenceSession(
                model_path,
                providers=["CPUExecutionProvider"],
            )

            class IndicSentimentClassifier:
                def predict(self, texts):
                    encoded = tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=MAX_TOKENS,
                        return_tensors="np",
                    )
                    available_inputs = set(encoded.keys())
                    model_inputs = {}
                    for model_input in session.get_inputs():
                        if model_input.name not in available_inputs:
                            raise ValueError(
                                f"Tokenizer did not provide model input {model_input.name!r}."
                            )
                        model_inputs[model_input.name] = encoded[model_input.name].astype(
                            np.int64,
                            copy=False,
                        )

                    logits = session.run(None, model_inputs)[0]
                    return [
                        id_to_label[int(index)]
                        for index in np.argmax(logits, axis=1)
                    ]

            _classifier = IndicSentimentClassifier()
            return _classifier
        except (HfHubHTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise SentimentAnalysisError(
                f"Could not load the Kannada-capable sentiment model "
                f"{MODEL_ID!r}: {exc}"
            ) from exc


def build_sentiment_summary(utterances):
    counts = {sentiment: 0 for sentiment in SENTIMENTS}
    speaker_counts = {}
    analyzed = 0

    for utterance in utterances:
        sentiment = utterance.get("sentiment")
        if sentiment not in counts:
            continue

        counts[sentiment] += 1
        analyzed += 1
        speaker = utterance.get("name") or "Unknown"
        speaker_counts.setdefault(
            speaker,
            {label: 0 for label in SENTIMENTS},
        )[sentiment] += 1

    percentages = {
        sentiment: round(count / analyzed * 100, 1) if analyzed else 0.0
        for sentiment, count in counts.items()
    }

    speakers = []
    for name, speaker_sentiments in speaker_counts.items():
        speaker_total = sum(speaker_sentiments.values())
        speakers.append({
            "name": name,
            "counts": speaker_sentiments,
            "percentages": {
                sentiment: round(count / speaker_total * 100, 1)
                for sentiment, count in speaker_sentiments.items()
            },
            "analyzed_utterances": speaker_total,
        })

    return {
        "counts": counts,
        "percentages": percentages,
        "analyzed_utterances": analyzed,
        "total_utterances": len(utterances),
        "unavailable_utterances": len(utterances) - analyzed,
        "speakers": speakers,
    }


def analyze_utterances(utterances):
    texts = []
    text_indices = []

    for index, utterance in enumerate(utterances):
        text = (utterance.get("transcription") or "").strip()
        utterance["sentiment"] = None

        if not text or text.casefold() == "no transcription available":
            utterance["sentiment_status"] = "empty"
        elif _UNRECOGNIZED_TRANSCRIPT.match(text):
            utterance["sentiment_status"] = "empty"
        elif not _has_supported_text(text):
            utterance["sentiment_status"] = "unsupported"
        else:
            utterance["sentiment_status"] = "pending"
            texts.append(text)
            text_indices.append(index)

    if texts:
        try:
            classifier = _get_classifier()
            predictions = []
            for start in range(0, len(texts), 16):
                predictions.extend(classifier.predict(texts[start:start + 16]))
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise SentimentAnalysisError(f"Sentiment inference failed: {exc}") from exc

        if len(predictions) != len(text_indices):
            raise SentimentAnalysisError(
                "Sentiment model returned an unexpected number of predictions."
            )

        for index, prediction in zip(text_indices, predictions):
            if prediction not in SENTIMENTS:
                raise SentimentAnalysisError(
                    f"Sentiment model returned unsupported label {prediction!r}."
                )
            utterances[index]["sentiment"] = prediction
            utterances[index]["sentiment_status"] = "analyzed"

    return build_sentiment_summary(utterances)
