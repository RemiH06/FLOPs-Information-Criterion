Set-Location $PSScriptRoot\..
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -q --upgrade pip
.venv\Scripts\python -m pip install -q torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -q -e ".[energy,dev]"
.venv\Scripts\python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
