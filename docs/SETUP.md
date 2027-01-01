# Running Pixels

## Inspect the published results

Open [Pixels_Phase3_Final.ipynb](../notebooks/Pixels_Phase3_Final.ipynb) in Colab or Jupyter. Keep `MODE = "review"` and run the cells in order. The notebook creates a fresh local working folder and a results ZIP. The first cell prints the folder name.

For a local review, use a Python 3.12 environment with Jupyter, NumPy, pandas, Pillow and Matplotlib. The recorded data are embedded. To run inference or training instead, see sections 11–12 of the notebook. Use a fresh storage path for each independent experiment. A persistent Colab folder can reuse completed runs.

## Rebuild the paper figures from the repository

The publication script writes files in its own directory. From the repository root, use a new copy of the results in a separate Python environment to preserve the archived outputs.

```bash
python -m pip install -r outputs/phase3/requirements.txt
python -c "import shutil; shutil.copytree('outputs/phase3', 'reproduction/phase3')"
python reproduction/phase3/build.py
```

Choose a new destination if the copy already exists. No model downloads are required. See the [figure captions](../outputs/phase3/README.md) and [input records](../outputs/README.md).

## Run the tests

Install a compatible PyTorch and torchvision pair for your machine. From the repository root in the activated application environment, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The pipeline tests cover image composition, annotations, group splitting, object matching and sample standard deviation. The Streamlit test runs all nine weights on one example using the CPU. For the pipeline checks alone, use `python -m unittest discover -s tests -p test_pipeline.py -v`.

## Streamlit Community Cloud

Set the entry point to `frontend/app.py`. Community Cloud installs Python packages from the root [requirements.txt](../requirements.txt) and Linux system libraries from [packages.txt](../packages.txt). The cloud environment resolves PyTorch and torchvision for its Python runtime. The Windows CPU installation instructions below apply only to local use.

## Run the inspection frontend (Windows)

Extract the repository, install Python 3.12, and double-click `START_PIXELS_WINDOWS.cmd`. The first run creates a virtual environment and downloads CPU dependencies. The local app opens at http://localhost:8501. Select a trained checkpoint, use the included paired example or upload your own images, and click Detect defects. For guided mode a corresponding aligned reference is required. No training or GPU is needed for inference.

Alternatively, run these commands from the repository root in Command Prompt.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1
```

Use this prototype for research demonstrations. Load only trusted checkpoints because serialized model files can execute code.
