# Entorno de desarrollo del proyecto final TinyLLM.
# Parte de una imagen que ya esta en esta PC (CUDA 12.1 con nvcc, ncu y compute-sanitizer)
# y le agrega lo que el enunciado pide y esa imagen no trae.
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive

# git, ninja, Nsight Systems (nsys) y g++-10/clang.
# g++-10 pasa a ser el compilador por defecto: al g++ 9.4 de Ubuntu 20.04 le falta
# libtsan_preinit.o y no puede enlazar con -fsanitize=thread.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        git ninja-build g++-10 clang util-linux cuda-nsight-systems-12-1 \
 && rm -rf /var/lib/apt/lists/* \
 && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-10 100 \
 && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-10 100 \
 && git config --system --add safe.directory '*'

# PyTorch 2.5.1: reference/train.py usa torch.amp.GradScaler, que no existe en 2.1.2.
# tokenizers es el punto de comparacion del tokenizador; matplotlib, para los graficos del reporte.
RUN (pip uninstall -y torchvision torchaudio torchtext torchdata || true) \
 && pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 \
 && pip install --no-cache-dir tokenizers matplotlib

# tsan-run: ejecuta un binario compilado con -fsanitize=thread sin ASLR.
# El kernel de WSL usa 32 bits de aleatoriedad de direcciones y TSan aborta con
# "unexpected memory mapping". Requiere iniciar el contenedor con dev.cmd tsan.
RUN printf '%s\n' \
      '#!/bin/sh' \
      'exec setarch "$(uname -m)" -R "$@"' \
      > /usr/local/bin/tsan-run \
 && chmod +x /usr/local/bin/tsan-run

WORKDIR /workspace
CMD ["bash"]
