## What goes in each folder

| Folder | What goes in it |
|---|---|
| `src/` | Shared Python code as `.py` files: the ring attractor model, the heading task, the RNN, training, and the analysis functions. Anything used by more than one notebook belongs here. |
| `notebooks/` | One Jupyter notebook per figure or experiment. Each notebook has one owner; nobody else edits it. |
| `models/` | Saved trained network weights, so nobody has to retrain to make a figure. |
| `figures/` | Image files produced by the code, for the slides and the paper. |

## Setup

Mac (Terminal):

```
git clone https://github.com/GITHUB-NAME/fly-compass-rnn.git
cd fly-compass-rnn
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```
git clone https://github.com/arielshani/fly-compass-rnn.git
cd fly-compass-rnn
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```


Run `git pull` before each time.