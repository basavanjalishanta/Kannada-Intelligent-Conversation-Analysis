import os
import tempfile
import unittest
from unittest.mock import patch

import app as flask_app
from sentiment_analysis import SentimentAnalysisError


class ResultsSentimentTests(unittest.TestCase):
    def test_sentiment_failure_keeps_transcript_results_available(self):
        with tempfile.TemporaryDirectory() as working_directory:
            previous_directory = os.getcwd()
            try:
                os.chdir(working_directory)
                with open("speaker_timeline.txt", "w", encoding="utf-8") as file:
                    file.write("0.00 - 1.00\n")
                with open("predicted_speakers.txt", "w", encoding="utf-8") as file:
                    file.write("Speaker 1\n")
                with open("audio_transcriptions.txt", "w", encoding="utf-8") as file:
                    file.write("ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ\n")
                os.mkdir("Speaker_Split_Audios")

                with patch.object(
                    flask_app,
                    "analyze_utterances",
                    side_effect=SentimentAnalysisError("model unavailable"),
                ):
                    response = flask_app.app.test_client().get(
                        "/results/recording.wav/1"
                    )

                self.assertEqual(response.status_code, 200)
                self.assertIn("model unavailable", response.get_data(as_text=True))
                self.assertIn("ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ", response.get_data(as_text=True))
                self.assertIn("Speaker 1", response.get_data(as_text=True))
            finally:
                os.chdir(previous_directory)


if __name__ == "__main__":
    unittest.main()
