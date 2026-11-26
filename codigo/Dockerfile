# llama.cpp con backend RPC (solo CPU: el host no tiene GPU NVIDIA)
# Etapa 1: compilación
FROM ubuntu:24.04 AS build
ARG LLAMA_TAG=b12751
RUN apt-get update && apt-get install -y --no-install-recommends \
      git cmake build-essential ca-certificates libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git clone --depth 1 --branch ${LLAMA_TAG} https://github.com/ggml-org/llama.cpp.git . \
    && git rev-parse HEAD > /src/LLAMA_COMMIT
RUN cmake -B build -DGGML_RPC=ON -DGGML_NATIVE=ON -DGGML_CUDA=OFF \
          -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j --target llama-server llama-cli ggml-rpc-server llama-bench \
    && ln -s ggml-rpc-server build/bin/rpc-server

# Etapa 2: runtime con herramientas de red y medición
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libcurl4 iproute2 iputils-ping iperf3 curl jq python3 procps ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/bin/ /usr/local/bin/
COPY --from=build /src/LLAMA_COMMIT /LLAMA_COMMIT
ENV LD_LIBRARY_PATH=/usr/local/bin
WORKDIR /work
CMD ["bash"]
