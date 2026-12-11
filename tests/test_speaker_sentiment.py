import unittest
from unittest.mock import patch

import sentiment_analysis
from segment_utils import list_segment_audio_files


class FakeClassifier:
    def predict(self, texts):
        return ["Positive", "Negative"][:len(texts)]


class SentimentAnalysisTests(unittest.TestCase):
    def test_empty_and_unsupported_text_skip_model_loading(self):
        utterances = [
            {"name": "A", "transcription": ""},
            {"name": "B", "transcription": "你好"},
            {"name": "A", "transcription": "🎵 1.wav:[Unrecognized Audio]"},
        ]

        with patch.object(
            sentiment_analysis,
            "_get_classifier",
            side_effect=AssertionError("Model should not load"),
        ):
            summary = sentiment_analysis.analyze_utterances(utterances)

        self.assertEqual(summary["analyzed_utterances"], 0)
        self.assertEqual(summary["unavailable_utterances"], 3)
        self.assertEqual(
            [row["sentiment_status"] for row in utterances],
            ["empty", "unsupported", "empty"],
        )

    def test_predictions_and_speaker_summary(self):
        utterances = [
            {"name": "A", "transcription": "ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ."},
            {"name": "B", "transcription": "I am sad."},
        ]

        with patch.object(sentiment_analysis, "_get_classifier", return_value=FakeClassifier()):
            summary = sentiment_analysis.analyze_utterances(utterances)

        self.assertEqual(
            [row["sentiment"] for row in utterances],
            ["Positive", "Negative"],
        )
        self.assertEqual(summary["counts"]["Positive"], 1)
        self.assertEqual(summary["counts"]["Negative"], 1)
        self.assertEqual(summary["percentages"]["Positive"], 50.0)
        self.assertEqual(summary["speakers"][0]["name"], "A")

    def test_segment_files_are_sorted_by_numeric_timestamps(self):
        names = [
            "speaker_10.00_to_11.00.wav",
            "speaker_2.00_to_3.00.wav",
            "speaker_1.00_to_2.00.wav",
        ]
        with patch("segment_utils.os.listdir", return_value=names):
            ordered = list_segment_audio_files("unused")

        self.assertEqual(
            ordered,
            [
                "speaker_1.00_to_2.00.wav",
                "speaker_2.00_to_3.00.wav",
                "speaker_10.00_to_11.00.wav",
            ],
        )


if __name__ == "__main__":
    unittest.main()
