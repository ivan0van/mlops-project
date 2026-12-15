FROM python:3.12.12-slim
RUN pip install --no-cache-dir --no-deps --target /opt/nvidia nvidia-pytriton==0.7.0 \
    && pip install --no-cache-dir faiss-cpu==1.13.2 numpy==1.26.4
ENV LD_LIBRARY_PATH=/opt/nvidia/nvidia_pytriton.libs \
    INDEX_PATH=/catalog/news.faiss OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN ln -s /opt/nvidia/pytriton/tritonserver /opt/tritonserver \
    && cp /opt/tritonserver/python_backend_stubs/3.12/triton_python_backend_stub /opt/tritonserver/backends/python/
COPY model_repository /models
CMD ["/opt/tritonserver/bin/tritonserver", "--model-repository=/models", "--backend-directory=/opt/tritonserver/backends", "--allow-gpu-metrics=false", "--exit-on-error=true"]
