@echo off
rem Construye (o reconstruye) la imagen tinyllm-dev a partir de env\Dockerfile.
docker build -t tinyllm-dev "%~dp0env"
