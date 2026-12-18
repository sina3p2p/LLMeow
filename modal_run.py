"""
Run any script in scripts/ on a Modal GPU, with the llmeow/ package next to it.

    # data (once; kept on the Volume, reused by every run)
    modal run --detach modal_run.py --script 1_prepare_imagenet.py   # ImageNet animals -> tokens
    modal run --detach scripts/2_caption_imagenet.py                  # captions (own Modal app)
    modal run --detach modal_run.py --script 3_prepare_text.py       # multilingual text replay

    # training (settings via --env, see llmeow/config.py)
    modal run --detach modal_run.py --script 4_train.py --env "RUN_NAME=stage1_see ..."

    # generation on the GPU (command-line arguments via --args)
    modal run --detach modal_run.py --script 5_generate.py --args "--run /workspace/runs/x --prompt 'a white fox'"

    # logs / stop / downloads
    modal app logs llm-image-gen -f
    modal app stop llm-image-gen
    modal volume get animal-ar runs/x/samples ./runs/x/samples

Keep --detach: the run then survives closing the terminal or Ctrl+C.
The Volume is mounted at /workspace.
"""

import os
import shlex
import threading

import modal

ROOT = os.path.dirname(os.path.abspath(__file__))
IGNORE = ["**/__pycache__/**", "**/*.pyc"]

# Hugging Face token (needed for ImageNet, which is gated). Create it once:
#   modal secret create huggingface HF_TOKEN=hf_xxx

app = modal.App("llm-image-gen")
vol = modal.Volume.from_name("animal-ar", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "torch",
        "torchvision",
        "transformers==4.51.3",
        "accelerate==1.6.0",
        "datasets==3.6.0",
        "imageio[ffmpeg]",
        "pillow",
    )
)
image = (image.add_local_dir(os.path.join(ROOT, "llmeow"), "/root/project/llmeow", ignore=IGNORE)
             .add_local_dir(os.path.join(ROOT, "scripts"), "/root/project/scripts", ignore=IGNORE))


@app.function(
    image=image,
    gpu="L40S",                       # "A100-80GB" for a bit more speed
    cpu=8,                            # image decoding / cropping in the prepare scripts
    memory=65536,                     # merging the ImageNet parts needs room
    timeout=24 * 60 * 60,             # Modal's maximum; long runs resume after a restart
    volumes={"/workspace": vol},
    secrets=[modal.Secret.from_name("huggingface")],
    retries=modal.Retries(max_retries=2, initial_delay=10.0),  # GPU preempted -> rerun; train.py resumes
)
def run(script: str, env: str = "", args: str = ""):
    """script: a file name in scripts/, e.g. 4_train.py"""
    import os
    import runpy
    import sys

    for kv in shlex.split(env):
        k, v = kv.split("=", 1)
        os.environ[k] = v
        print(f"env {k}={v}", flush=True)
    os.chdir("/root/project")
    sys.path.insert(0, "/root/project")
    path = f"/root/project/scripts/{os.path.basename(script)}"
    sys.argv = [path] + shlex.split(args)

    # Persist outputs to the Volume regularly, not only when the run ends
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:
                print("volume commit failed:", e, flush=True)

    threading.Thread(target=committer, daemon=True).start()
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    finally:
        stop.set()
        vol.commit()


@app.local_entrypoint()
def main(script: str = "4_train.py", env: str = "", args: str = ""):
    # spawn: the run keeps going on Modal even if this terminal is closed or Ctrl+C'd
    call = run.spawn(script, env, args)
    print(f"Started {script} ({call.object_id}).")
    print("Follow the logs:  modal app logs llm-image-gen -f")
    print("Stop it:          modal app stop llm-image-gen")
