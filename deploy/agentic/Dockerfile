ARG NEBULA_IMAGE=crpi-gypmpeezce9cnlw4.cn-hangzhou.personal.cr.aliyuncs.com/xengine/nebula@sha256:66fec30b621d2356d248348ede0e8abb6d648dd881d0dffe9cea4d76def1bdbf
ARG XENGINE_IMAGE=crpi-gypmpeezce9cnlw4.cn-hangzhou.personal.cr.aliyuncs.com/xengine/xengine@sha256:314ac475b14dfc7093c4a2df225167e07895aae6cc5e02ba69c5c7d1b2c80baf
FROM ${NEBULA_IMAGE} AS gateway
FROM ${XENGINE_IMAGE}
ARG XENGINE_GIT_REV
ARG NEBULA_IMAGE
LABEL org.opencontainers.image.title="XEngine" \
      org.opencontainers.image.version="1.7.7" \
      org.opencontainers.image.revision="${XENGINE_GIT_REV}" \
      xengine.nebula_image="${NEBULA_IMAGE}"
COPY --from=gateway /usr/local/bin/nebula /usr/local/bin/nebula
COPY deploy/agentic/agentic.py /opt/xengine/agentic.py
# Refresh the Python worker and offline kernels on top of the pinned server image.
COPY worker /opt/xengine/worker
RUN cd /opt/xengine/worker/third_party && sha256sum -c evokernels.sha256 && \
    python3 -m pip install --no-index --no-deps --force-reinstall evokernels-0.2.10-py3-none-any.whl && \
    python3 -m pip install --no-index --no-deps --force-reinstall --no-build-isolation /opt/xengine/worker
RUN python3 -c "from importlib.metadata import version; assert version('xengine-worker') == '1.7.7'; assert version('evokernels') == '0.2.10'" && \
    nebula up --help >/dev/null && xe-server serve --help >/dev/null
EXPOSE 8081
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=15s --timeout=6s --start-period=30m --retries=3 \
  CMD ["python3", "/opt/xengine/agentic.py", "health"]
ENTRYPOINT ["python3", "-u", "/opt/xengine/agentic.py"]
CMD ["serve"]
