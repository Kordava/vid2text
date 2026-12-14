# Vid2Text

Editors can turn a local recording into a UTF-8 transcript and timestamped SRT subtitles. Give Vid2Text a short training video that says “Welcome to the City Museum. Please use the main entrance.” and it produces plain text for review and timed cues for a video player. The [demo](#run-and-verify-the-demo) builds a synthetic recording and uses the real Whisper Tiny model on a CPU.

## Requirements

The demo was verified on Linux x86-64 with CPython 3.12.3, FFmpeg and ffprobe 6.1.1, and eSpeak NG 1.51. The Python environment used pip 24.0, setuptools 84.2.1, wheel 0.48.0, PyTorch 2.7.1+cpu, faster-whisper 1.2.1, PyAV 18.1.0, CTranslate2 4.9.3, Typer 0.21.1, and pytest 9.0.3. eSpeak NG is only needed to generate the demo input.

### Install

Run these commands from the Vid2Text source directory with FFmpeg and ffprobe on your PATH.

```bash
repo="$PWD"
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'setuptools==84.2.1' 'wheel==0.48.0'
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
python -m pip install --no-build-isolation . 'faster-whisper==1.2.1' 'av==18.1.0' 'typer==0.21.1' 'pytest==9.0.3'
```

PyAV stays below 19 because released faster-whisper still passes an audio-decoding option that PyAV 19 removed. [Upstream compatibility issue](https://github.com/SYSTRAN/faster-whisper/issues/1589)

## Run and verify the demo

In the same shell, create a working directory outside the source tree. The first call downloads Whisper Tiny from Hugging Face. Subsequent commands use the cached model and keep media processing local. The checked model snapshot was `d90ca5fe260221311c53c58e660288d3deb8d356`.

```bash
demo_dir="$(mktemp -d)"
cd "$demo_dir"
export HF_HOME="$demo_dir/hf"
export HF_HUB_DISABLE_XET=1
python -c 'from faster_whisper.utils import download_model; print(download_model("tiny"))'
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2

espeak-ng -v en-us -s 135 -w speech.wav 'Welcome to the city museum. Please use the main entrance.'
ffmpeg -v error -f lavfi -i color=c=black:s=320x180:r=25 -i speech.wav \
  -af 'apad=pad_dur=1' -c:v mpeg4 -c:a aac -shortest museum.mp4
vid2text transcribe museum.mp4 --lang en --device cpu --model tiny --timestamps
python "$repo/examples/verify_demo.py" museum.mp4 'Welcome to the City Museum. Please use the main entrance.'
```

The check reports that `museum.txt` contains both sentences and that the ordered cues in `museum.srt` contain the same words within the clip duration. Punctuation, capitalization, and cue lengths can vary with recognition and decoding versions.

A clip without an audio stream exits with status 1 and leaves both output paths absent.

```bash
ffmpeg -v error -f lavfi -i color=c=black:s=320x180:r=25 -t 2 -c:v mpeg4 silent.mp4
status=0
vid2text transcribe silent.mp4 --lang en --device cpu --model tiny --timestamps || status=$?
test "$status" -eq 1 && test ! -e silent.txt && test ! -e silent.srt
```

For your own media, pass a local file instead of `museum.mp4`. By default, the TXT file is written next to the input. Use `--out-dir` to choose another folder, `--no-overwrite` to skip an existing TXT file, `--lang auto` to detect the language, and `--timestamps` to request SRT.

## Engineering decision

The [CLI](vid2text/cli.py#L92) sends the same recognized segments to two output paths. The TXT writer produces readable paragraphs. The [SRT formatter](vid2text/aggregate.py#L122) uses the start and end times from the recognizer. Giving each text line a fixed display duration would drift when speech speeds up or pauses. With SRT enabled, a failed subtitle write yields a nonzero exit even when the TXT file was already written. The [CLI tests](tests/test_cli.py#L21) cover this partial output and check that failed recognition leaves no outputs.

## Run the tests

Use the activated environment from the installation step and run the complete suite from the source directory.

```bash
cd "$repo"
python -m pytest
```
