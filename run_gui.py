"""Launch MeetingAI locally:  python run_gui.py   (set MEETINGAI_FT_PATH to the fine-tuned checkpoint folder)"""
import argparse
from meetingai.gui import MeetingAIApp

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860); ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    MeetingAIApp().build().queue().launch(server_name="127.0.0.1", server_port=a.port, share=a.share)
