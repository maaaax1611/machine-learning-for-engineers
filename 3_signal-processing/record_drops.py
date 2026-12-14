"""
record_drops.py – record the sound of falling objects with the PC microphone
=============================================================================
Machine Learning for Engineers – Chapter 4, Exercise: Object Detection with Audio Data

Usage (in a terminal, in the folder of this script):
    pip install sounddevice soundfile numpy
    python record_drops.py --list                      # show available microphones
    python record_drops.py --label pen                 # record 25 s, saved as audio_data/pen_01.wav
    python record_drops.py --label pencil --seconds 30 --device 1

The label you give is the ground truth: it becomes part of the file name
(<label>_<number>.wav) and is read again by the notebook.

Protocol (keep it identical for every recording!):
    * same drop height (e.g. 30 cm, mark it on a ruler)
    * same surface (e.g. the same table) and same drop position
    * same microphone position and distance (e.g. 30 cm next to the drop position)
    * one object per recording, drop it about every 2-3 seconds (8-12 drops per recording)
    * quiet room, no talking during the recording
"""
import argparse
import os
import time

import numpy as np

try:
    import sounddevice as sd        # access to the microphone
    import soundfile as sf          # writing .wav files
except ImportError as err:          # clear message instead of a long traceback
    raise SystemExit("Please install the packages first:  pip install sounddevice soundfile numpy") from err


def next_file_name(folder, label):
    """Return the next free file name, e.g. audio_data/pen_03.wav."""
    os.makedirs(folder, exist_ok=True)
    number = 1
    while os.path.exists(os.path.join(folder, f"{label}_{number:02d}.wav")):
        number += 1
    return os.path.join(folder, f"{label}_{number:02d}.wav")


def main():
    parser = argparse.ArgumentParser(description="Record falling-object sounds for the audio classification exercise.")
    parser.add_argument("--label", help="name of the object, e.g. pen, pencil, wooden_stick (no spaces)")
    parser.add_argument("--seconds", type=float, default=25, help="recording length in seconds (20-30 recommended)")
    parser.add_argument("--rate", type=int, default=44100, help="sampling rate in Hz (default 44100)")
    parser.add_argument("--device", type=int, default=None, help="microphone number from --list (default: system default)")
    parser.add_argument("--folder", default="audio_data", help="output folder (default: audio_data)")
    parser.add_argument("--list", action="store_true", help="list the audio devices and exit")
    args = parser.parse_args()

    if args.list:
        print(sd.query_devices())                     # all input/output devices with their numbers
        return
    if not args.label:
        parser.error("please give the object name with --label, e.g. --label pen")

    label = args.label.strip().lower().replace(" ", "_")
    file_name = next_file_name(args.folder, label)

    print(f"Recording '{label}' for {args.seconds:.0f} s at {args.rate} Hz -> {file_name}")
    print("Drop the object from the marked height about every 2-3 seconds.")
    for count in (3, 2, 1):                           # short countdown so you are ready
        print(f"  starting in {count} ...")
        time.sleep(1)
    print("  RECORDING - drop now!")

    audio = sd.rec(int(args.seconds * args.rate), samplerate=args.rate, channels=1,
                   dtype="float32", device=args.device)   # start the recording (non-blocking)
    sd.wait()                                         # wait until the recording is finished
    audio = audio[:, 0]                               # 2D (samples x 1 channel) -> 1D array

    peak = float(np.max(np.abs(audio)))
    sf.write(file_name, audio, args.rate)             # save as 32-bit float .wav
    print(f"Saved {file_name}  (peak level {peak:.2f})")
    if peak > 0.99:
        print("WARNING: the signal is clipped - move the microphone further away or reduce the input volume.")
    elif peak < 0.05:
        print("WARNING: the signal is very quiet - move the microphone closer or increase the input volume.")


if __name__ == "__main__":
    main()
