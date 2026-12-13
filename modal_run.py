"""
Run any script of this project on a Modal GPU. All project files must be in this folder.

    # one time: build a dataset (kept on the Volume, reused by every run)
    modal run --detach modal_run.py --script prepare_data.py          # AFHQ + Oxford Pets
    modal run --detach modal_run.py --script prepare_imagenet.py      # ImageNet animals (needs HF token)

    # training runs (settings via --env, see config.py)
    modal run --detach modal_run.py --script train.py --env "RUN_NAME=qwen05b_v2 EPOCHS=5"
    modal run --detach modal_run.py --script train.py --env \
        "RUN_NAME=imnet_animals_2d DATA_PATH=/workspace/datasets/imagenet_animals.pt EPOCHS=2 EVAL_EVERY=2000 SAVE_EVERY=1000 VAL_IMAGES=2000"
    modal run --detach modal_run.py --script train.py \
        --env "RUN_NAME=smol360_v2 LLM_ID=HuggingFaceTB/SmolLM2-360M EPOCHS=8"

    # generation on the GPU (command-line arguments via --args)
    modal run modal_run.py --script generate.py \
        --args "--run /workspace/runs/qwen05b_v2 --sweep --out /workspace/generated"

    # logs / downloads
    modal app logs llm-image-gen
    modal volume get animal-ar runs/qwen05b_v2/samples ./samples_qwen05b_v2

The Volume is mounted at /workspace, so the same scripts also run on RunPod.
"""

import shlex
import threading

import modal

FILES = ["config.py", "vq_model.py", "image_lm.py", "data.py", "media.py",
         "prepare_data.py", "prepare_imagenet.py", "train.py", "generate.py"]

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
for f in FILES:
    image = image.add_local_file(f, f"/root/project/{f}")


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
    import os
    import runpy
    import sys

    for kv in shlex.split(env):
        k, v = kv.split("=", 1)
        os.environ[k] = v
        print(f"env {k}={v}", flush=True)
    os.chdir("/root/project")
    sys.path.insert(0, "/root/project")
    sys.argv = [script] + shlex.split(args)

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
        runpy.run_path(f"/root/project/{script}", run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    finally:
        stop.set()
        vol.commit()


@app.local_entrypoint()
def main(script: str = "train.py", env: str = "", args: str = ""):
    call = run.spawn(script, env, args)
    print(f"Started {script} ({call.object_id}).")
    print("Follow the logs:  modal app logs llm-image-gen")
    print("Stop it:          modal app stop llm-image-gen")