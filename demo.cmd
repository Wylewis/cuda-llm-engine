@echo off
rem La demo de 3 minutos del servidor, dentro del entorno del proyecto. El guion
rem esta en docs\demo.md.
rem
rem   demo.cmd            la demo; espera Enter antes de cada escena
rem   demo.cmd preparar   solo compila, para hacerlo antes de grabar
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUN=./tools/demo.sh"
if /i "%~1"=="preparar" set "RUN=cmake -S . -B build-cuda -DUSE_CUDA=ON && cmake --build build-cuda -j 16 --target serve && echo Listo."
docker run --rm -it --gpus all -v "%ROOT%:/workspace" -w /workspace tinyllm-dev bash -c "%RUN%"
