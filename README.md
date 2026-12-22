## starting a python virtual environment:
    python3 --version
    python3 -m venv .venv
    source .venv/bin/activate

## for installing uv
    python3 -m pip install --user uv

## running main.py
    uv run python main.py

## debuggin in VS Code:
Use VS Code’s debugger with the project environment uv created:

In VS Code, press Cmd+Shift+P, run Python: Select Interpreter, and select the interpreter under this project’s .venv.
Open 3_raw_react_prompt.py. Click in the gutter next to the line where you want execution to pause; a red dot indicates a breakpoint. For example, set one on the run_agent(question) call or inside run_agent().
Press F5 and choose Python Debugger: Python File if prompted. VS Code will run the file using the selected .venv interpreter, where uv installed the dependencies.
When execution pauses, use F10 to step over, F11 to step into, F5 to continue, and Shift+F5 to stop. If your Mac maps these to system keys, use Fn with the function key.
