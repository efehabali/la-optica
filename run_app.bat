@echo off
setlocal
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run optical_lens_simulator/app_streamlit.py
) else (
    python -m streamlit run optical_lens_simulator/app_streamlit.py
)
pause

