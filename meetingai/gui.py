"""Gradio GUI: upload/record, playback, waveform / spectrogram / MFCC, speaker count, model choice,
searchable transcript (speaker + timestamp + language), TXT/JSON export, progress and error handling."""
import html
import re
import traceback
from typing import Optional
import gradio as gr
from .audio import AudioError, load_audio, plot_mfcc, plot_spectrogram, plot_waveform
from .config import VADConfig
from .export import fmt_time, write_exports
from .asr import language_name
from .pipeline import MODEL_KEYS, MODEL_LABELS, MeetingPipeline, ModelRegistry
from .vad import vad_chunks

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]
CHOICES = [(MODEL_LABELS[k], k) for k in MODEL_KEYS]


def render_transcript(result, query: str = "", only_matches: bool = False) -> str:
    if result is None:
        return "<p style='color:#888'>No transcript yet. Upload audio and press <b>Transcribe</b>.</p>"
    if not result.utterances:
        return "<p> No speech detected.</p>"
    q = (query or "").strip()
    pat = re.compile(re.escape(q), re.I) if q else None
    spk_color = {}
    rows, n_match = [], 0
    for u in result.utterances:
        hit = bool(pat and pat.search(u.text))
        n_match += hit
        if only_matches and pat and not hit:
            continue
        col = spk_color.setdefault(u.speaker, COLORS[len(spk_color) % len(COLORS)])
        text = html.escape(u.text)
        if pat:
            text = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", text)
        lang = f" <span style='background:#eee;border-radius:4px;padding:0 5px;font-size:11px'>{html.escape(language_name(u.language))}</span>" if u.language else ""
        rows.append(f"<div style='margin:6px 0;line-height:1.45'><span style='color:#777;font-family:monospace;font-size:12px'>"
                    f"[{fmt_time(u.start)} - {fmt_time(u.end)}]</span> <b style='color:{col}'>{html.escape(u.speaker)}</b>{lang}: {text}</div>")
    head = f"<p style='color:#555'>{n_match} matching line(s) for “{html.escape(q)}”</p>" if pat else ""
    return head + ("".join(rows) or "<p>No lines match your search.</p>")


class MeetingAIApp:
    def __init__(self, pipeline: Optional[MeetingPipeline] = None):
        self.pipeline = pipeline or MeetingPipeline(ModelRegistry())
        self._cache = (None, None, None)          # (path, mtime, audio) so plot sliders don't re-decode

    def _audio(self, path):
        import os
        key = (path, os.path.getmtime(path))
        if self._cache[:2] != key:
            y, info = load_audio(path)
            self._cache = (key[0], key[1], (y, info))
        return self._cache[2]

    #  handlers (also called by tests)
    def plots(self, path, t_start, window):
        if not path:
            return None, None, None, "Upload or record audio to begin."
        try:
            y, info = self._audio(path)
        except AudioError as e:
            return None, None, None, f" {e}"
        iv, _ = vad_chunks(y, info.sr)
        msg = f"**{info.duration_s:.1f} s**, 16 kHz mono (normalised)."
        if info.is_silent:
            msg += " The recording looks silent."
        return (plot_waveform(y, info.sr, iv), plot_spectrogram(y, info.sr, t_start, window), plot_mfcc(y, info.sr, t_start, window), msg)

    def analyze(self, path, model_key, num_speakers, margin_db, merge_gap, min_speech, progress=None):
        """-> (status_md, transcript_html, txt_file, json_file, result_state, details_md)"""
        if not path:
            return "Please upload or record an audio file first.", render_transcript(None), None, None, None, ""
        cfg = VADConfig(margin_db=float(margin_db), merge_gap_s=float(merge_gap), min_speech_s=float(min_speech))
        try:
            res = self.pipeline.run(path, model_key, int(num_speakers), cfg, (lambda f, m: progress(f, desc=m)) if progress else None)
        except AudioError as e:
            return f"**Invalid audio:** {e}", render_transcript(None), None, None, None, ""
        except FileNotFoundError as e:
            return f"{e}", render_transcript(None), None, None, None, ""
        except Exception as e:                                                       # keep the UI alive, log the cause
            traceback.print_exc()
            return f"**Error ({type(e).__name__}):** {e}", render_transcript(None), None, None, None, ""
        if not res.utterances:
            return (" ".join(res.warnings) or "No speech detected."), render_transcript(res), None, None, res, self._details(res)
        txt, js = write_exports(res)
        status = f"Done in {res.timings.get('total', 0):.1f} s — {len(res.utterances)} utterances, {len({u.speaker for u in res.utterances})} speaker(s)."
        if res.warnings:
            status += "\n" + " ".join(res.warnings)
        return status, render_transcript(res), txt, js, res, self._details(res)

    @staticmethod
    def _details(res):
        t = ", ".join(f"{k}: {v:.1f}s" for k, v in res.timings.items())
        langs = sorted({u.language for u in res.utterances if u.language})
        return (f"**Model:** {res.model_label}  \n**Audio:** {res.duration_s:.1f} s  \n**Speech chunks:** {len(res.chunks)}  \n"
                f"**Timings:** {t}" + (f"  \n**Languages detected:** {', '.join(language_name(l) for l in langs)}" if langs else ""))

    # layout
    def build(self):
        with gr.Blocks(title="MeetingAI") as demo:
            gr.Markdown("# 🎙️ MeetingAI — Intelligent Meeting Assistant\nVAD → Whisper → ECAPA speaker diarization → searchable transcript.")
            state = gr.State(None)
            with gr.Row():
                with gr.Column(scale=2):
                    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Meeting audio (WAV / MP3) — playback included")
                    model = gr.Radio(CHOICES, value="baseline", label="Speech recognition model")
                    spk = gr.Radio([2, 3, 4], value=4, label="Number of speakers")
                    with gr.Accordion("Voice activity detection (VAD)", open=False):
                        margin = gr.Slider(4, 30, value=12, step=1, label="Threshold margin above noise floor (dB)")
                        gap = gr.Slider(0.1, 2.0, value=0.4, step=0.05, label="Merge gap (s)")
                        minsp = gr.Slider(0.1, 1.0, value=0.25, step=0.05, label="Minimum speech length (s)")
                    run = gr.Button("Transcribe", variant="primary")
                    status = gr.Markdown("Ready.")
                with gr.Column(scale=3):
                    with gr.Tabs():
                        with gr.Tab("Transcript"):
                            with gr.Row():
                                q = gr.Textbox(label="Search transcript", placeholder="type a word or phrase…", scale=3)
                                only = gr.Checkbox(label="Only matching lines", scale=1)
                            transcript = gr.HTML(render_transcript(None))
                            with gr.Row():
                                f_txt = gr.File(label="Download TXT")
                                f_json = gr.File(label="Download JSON")
                            details = gr.Markdown()
                        with gr.Tab("Audio analysis"):
                            audio_msg = gr.Markdown()
                            with gr.Row():
                                t0 = gr.Slider(0, 3600, value=0, step=1, label="Spectrogram / MFCC start (s)")
                                win = gr.Slider(5, 60, value=30, step=5, label="Window (s)")
                            p_wave, p_spec, p_mfcc = gr.Plot(label="Waveform"), gr.Plot(label="Spectrogram"), gr.Plot(label="MFCC")
            plot_in, plot_out = [audio, t0, win], [p_wave, p_spec, p_mfcc, audio_msg]
            audio.change(self.plots, plot_in, plot_out)
            t0.release(self.plots, plot_in, plot_out)
            win.release(self.plots, plot_in, plot_out)

            def _run(path, m, k, mg, gp, ms, progress=gr.Progress()):
                return self.analyze(path, m, k, mg, gp, ms, progress)
            run.click(_run, [audio, model, spk, margin, gap, minsp], [status, transcript, f_txt, f_json, state, details])
            rerender = lambda res, query, only_m: render_transcript(res, query, only_m)
            q.change(rerender, [state, q, only], transcript)
            only.change(rerender, [state, q, only], transcript)
        return demo
