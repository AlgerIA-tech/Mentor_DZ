FROM nikolaik/python-nodejs:python3.11-nodejs20

WORKDIR /root/mentor-rag

COPY requirements-docker.txt .

RUN pip install --no-cache-dir torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements-docker.txt

