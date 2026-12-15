# llm-training

Trains a small GPT-style language model on [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (`sample/10BT`), streamed from the Hugging Face Hub. Training resumes automatically if it stops.

## Running on Colab

**1. Package the code** (on your machine):

```bash
./package_for_colab.sh
```

This creates `colab_bundle.zip` with everything except `driver.py`.

**2. In Colab**, use a GPU runtime (Runtime → Change runtime type), upload `colab_bundle.zip`, and run:

```python
from google.colab import drive
drive.mount('/content/drive')
!unzip -o colab_bundle.zip
!pip install -q -r requirements.txt
```

**3. Train:** paste the contents of `driver.py` into a new cell and run it.

Checkpoints and `progress.json` are saved to `PROJECT_DIR` on Google Drive (set in `driver.py`).

## Resuming

Re-run the same cells. Training continues from the epoch and row in `progress.json`, losing at most the last `CHECKPOINT_EVERY` steps. After a disconnect, run step 2 again first, because files in `/content` are erased.

If it prints `No progress found, starting from scratch`, check that Drive is mounted and `PROJECT_DIR` is unchanged.

## Generating text

Run the generation snippet at the bottom of `driver.py` on its own. It loads the newest checkpoint from `PROJECT_DIR`.

## Notes

- Model settings (`CONTEXT_WINDOW`, `EMBEDDING_LENGTH`, number of layers) must stay the same across resumed runs.
- If you hit a CUDA out-of-memory error, restart the session (Runtime → Restart session) before retrying.
- After changing any file other than `driver.py`, rebuild the zip, re-upload it, and restart the session.
