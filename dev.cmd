@echo off
rem Abre una terminal Linux con la GPU dentro del entorno del proyecto.
rem Esta carpeta se ve dentro del contenedor como /workspace.
rem
rem   dev.cmd        terminal normal
rem   dev.cmd tsan   terminal para ThreadSanitizer: quita el filtro de llamadas al
rem                  sistema (seccomp) de ESE contenedor, necesario para tsan-run.
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "SEC="
if /i "%~1"=="tsan" set "SEC=--security-opt seccomp=unconfined"
docker run --rm -it --gpus all --shm-size 2g %SEC% -v "%ROOT%:/workspace" -w /workspace tinyllm-dev bash
