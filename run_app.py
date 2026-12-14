from app.predictor import FakeReviewDetector
from app.ui import build_ui


def main():
    detector = FakeReviewDetector()
    demo, theme, custom_css = build_ui(detector)
    demo.launch(
        inbrowser=True,
        theme=theme,
        css=custom_css,
    )


if __name__ == "__main__":
    main()