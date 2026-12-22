# Start from an official slim image with Python 3.14 (slim = smaller, fewer extras)
FROM python:3.14-slim

# Work inside /app in the image
WORKDIR /app

# 0) Install the CPU-only PyTorch first (the default one pulls GBs of NVIDIA GPU libraries we can't use)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 1) Copy ONLY the package list first (so the slow install is cached)
COPY requirements.txt .

# 2) Install the packages (--no-cache-dir keeps the image smaller)
RUN pip install --no-cache-dir -r requirements.txt

# 3) Now copy the rest of the code
COPY . .

# The API listens on port 8000
EXPOSE 8000

# Start the API when the container starts
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]