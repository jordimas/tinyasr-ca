FROM rust:1.93-bookworm AS runtime
RUN git init /tinyasr && \
    git -C /tinyasr remote add origin https://github.com/dkaraush/tinyasr.git && \
    git -C /tinyasr fetch --filter=blob:none --depth 1 origin c2e03f26442ab2e4b9e14c3919a85eede2f86d84 && \
    git -C /tinyasr checkout FETCH_HEAD -- Cargo.toml src && \
    cargo rustc --manifest-path /tinyasr/Cargo.toml --release --features c-api --lib --crate-type cdylib

FROM python:3.12-bookworm@sha256:1881c05f01b230414fa4b1fc23f0ac4890a34d1ebdfddbf8e06324dc0bf02ff3

COPY requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir uv==0.14.0 && \
    uv pip install --no-cache --system -r /opt/requirements.txt && pip check
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/nvtx/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/usr/local/lib/python3.12/site-packages/torch/lib

RUN git init /opt/icefall && \
    git -C /opt/icefall fetch --depth 1 https://github.com/k2-fsa/icefall.git b7d623af542d6100cbe0e982bf69ca36dbc5fe83 && \
    git -C /opt/icefall checkout FETCH_HEAD
RUN hf download TelegramMessenger/TinyASR --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239 \
    --include 'train/*' --include 'checkpoints/float32/en-es-it-pt/config.json' \
    --include 'checkpoints/float32/en-es-it-pt/model.safetensors' --include 'models/silero_vad.onnx.gz' \
    --local-dir /opt/upstream
RUN git init /opt/softcatala && \
    git -C /opt/softcatala fetch --depth 1 https://github.com/Softcatala/ai-eval-catalan.git 8d64c47e4398ad9db6a6fcbc4b9cf3afbb5e875c && \
    git -C /opt/softcatala checkout FETCH_HEAD -- asr && \
    uv pip install --system --no-cache jiwer==4.0.0 && \
    uv pip install --target /opt/prepare --no-cache datasets==2.21.0 'huggingface-hub<1' pyarrow==19.0.1 pandas==2.3.3 'numpy<2' librosa==0.11.0
COPY --from=runtime /tinyasr/target/release/libtinyasr.so /opt/libtinyasr.so
COPY activation_store.py /opt/upstream/train/zipformer_v9a/activation_store.py
COPY tinyasr.patch /opt/tinyasr.patch
RUN patch -d /opt/upstream -p1 < /opt/tinyasr.patch && \
    test -s /opt/upstream/checkpoints/float32/en-es-it-pt/model.safetensors
WORKDIR /job
