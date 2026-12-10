FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -e .

EXPOSE 8000 8080
CMD ["python3", "-m", "k4v4_attention.inference_api", "--model", "Qwen/Qwen2.5-1.5B-Instruct", "--port", "8000"]
