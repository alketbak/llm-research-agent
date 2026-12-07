FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch for sentence-transformers. From the default index, pip on
# Linux installs the CUDA build, which adds several GB of GPU libraries.
# Keep the version in sync with torch in requirements.txt.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model into the image at build time, so
# /find-references never has to download it at runtime. Hugging Face Spaces
# run the container as user ID 1000, which may not be able to write a model
# cache. Keep the name in sync with EMBEDDING_MODEL in reference_finder.py.
ENV HF_HOME=/app/.cache/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
