FROM quay.io/ascend/vllm-ascend:v0.11.0rc0

ENV ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_AICPU_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_OPP_PATH=/usr/local/Ascend/ascend-toolkit/latest/opp \
    TOOLCHAIN_HOME=/usr/local/Ascend/ascend-toolkit/latest/toolkit \
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    PATH=/usr/local/node/bin:/usr/local/Ascend/ascend-toolkit/latest/bin:/usr/local/Ascend/ascend-toolkit/latest/compiler/ccec_compiler/bin:/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib:/usr/local/python3.11.13/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/opskernel:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/nnengine:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:${LD_LIBRARY_PATH} \
    PYTHONPATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH}

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates xz-utils ripgrep git && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://nodejs.org/dist/v22.14.0/node-v22.14.0-linux-arm64.tar.xz -o /tmp/node.tar.xz \
 && mkdir -p /usr/local/node \
 && tar -xJf /tmp/node.tar.xz -C /usr/local/node --strip-components=1 \
 && rm -f /tmp/node.tar.xz \
 && npm install -g @openai/codex \
 && ln -sf /usr/local/node/bin/node /usr/local/bin/node \
 && ln -sf /usr/local/node/bin/npm /usr/local/bin/npm \
 && ln -sf /usr/local/node/bin/codex /usr/local/bin/codex \
 && node -v && codex --version

RUN mkdir -p /workspace /opt/c2a_tools

COPY c2a_profile.py /opt/c2a_tools/c2a_profile.py
RUN chmod +x /opt/c2a_tools/c2a_profile.py && ln -sf /opt/c2a_tools/c2a_profile.py /usr/local/bin/c2a-profile

WORKDIR /workspace
ENTRYPOINT []
CMD ["sleep", "infinity"]
