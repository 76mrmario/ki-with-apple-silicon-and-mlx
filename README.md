# ki-with-apple-silicon-and-mlx

I've testet AI programming with Apple Silicon and the mlx python implementation.
The result is a small chat agent that answers your queries until you type quit or exit.

First clone the Repo
```
git clone https://github.com/76mrmario/ki-with-apple-silicon-and-mlx.git
```
And create an virtual environment
```
python3 -m venv .venv
```
and activate it
```
source .venv/bin/activate
```
Next install requirements.txt
```
pip install -r requirements.txt
```
Run the programm.
```
python3 main.py
```
## Tested with Python 3.12, 3.14 is problematic
For explicit use of python 3.12 
- I use brew
- create a venv
- check version
```
brew install python@3.12
python3.12 -m venv .venv
python --version

